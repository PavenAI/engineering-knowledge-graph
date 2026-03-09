"""Background worker — runs the Drive polling loop and Slack event listener.

This is the entry point for the worker process that handles continuous ingestion.
Run with: python -m src.workers.background
"""

import asyncio
import logging
import signal
import sys

from src.config import settings

logger = logging.getLogger(__name__)


async def run_workers():
    """Initialize and run all background workers."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    logger.info("Starting background workers...")

    # Import and initialize shared services
    from src.extraction.entity_extractor import EntityExtractor
    from src.graph.graph_builder import GraphBuilder
    from src.ingestion.coordinator import IngestionCoordinator
    from src.pipeline.query_engine import QueryEngine
    from src.state.ingestion_tracker import IngestionTracker
    from src.vector.embeddings import EmbeddingService
    from src.vector.vector_store import VectorStore
    from src.graph.graph_queries import GraphQueryEngine

    # Initialize core services
    graph_builder = None
    graph_queries = None
    vector_store = None
    query_engine = None

    try:
        graph_builder = GraphBuilder()
        graph_builder.connect()
    except Exception as e:
        logger.warning(f"Neo4j connection failed: {e}")

    try:
        graph_queries = GraphQueryEngine()
        graph_queries.connect()
    except Exception as e:
        logger.warning(f"Graph query engine init failed: {e}")

    try:
        embedding_service = EmbeddingService()
        vector_store = VectorStore(embedding_service)
    except Exception as e:
        logger.warning(f"Vector store init failed: {e}")

    if vector_store and graph_queries:
        query_engine = QueryEngine(vector_store, graph_queries)

    # Initialize tracker and coordinator
    tracker = IngestionTracker()
    tracker.connect()

    entity_extractor = EntityExtractor()

    coordinator = IngestionCoordinator(
        tracker=tracker,
        entity_extractor=entity_extractor,
        graph_builder=graph_builder,
        vector_store=vector_store,
    )

    # Collect async tasks to run concurrently
    tasks = []

    # --- Google Drive Watcher ---
    if settings.google_drive_enabled:
        try:
            from src.watchers.drive_watcher import DriveWatcher

            drive_watcher = DriveWatcher(coordinator=coordinator, tracker=tracker)
            drive_watcher.connect()
            tasks.append(asyncio.create_task(drive_watcher.watch_loop()))
            logger.info("Google Drive watcher started")
        except Exception as e:
            logger.error(f"Failed to start Drive watcher: {e}", exc_info=True)
    else:
        logger.info("Google Drive watcher disabled (GOOGLE_DRIVE_ENABLED=false)")

    # --- Slack Bot + Channel Watcher ---
    if settings.slack_enabled and settings.slack_bot_token and settings.slack_app_token:
        try:
            from src.bot.slack_bot import HandbookBot
            from src.watchers.slack_watcher import SlackWatcher

            # Create the bot (which creates the Slack Bolt app)
            if query_engine:
                bot = HandbookBot(query_engine=query_engine)

                # Wire the channel watcher into the same Bolt app
                monitored_channels = [
                    ch.strip()
                    for ch in settings.slack_monitored_channels.split(",")
                    if ch.strip()
                ]
                if monitored_channels:
                    slack_watcher = SlackWatcher(
                        app=bot.app,
                        coordinator=coordinator,
                        monitored_channels=monitored_channels,
                    )
                    tasks.append(asyncio.create_task(slack_watcher.flush_loop()))
                    logger.info(
                        f"Slack channel watcher started for {len(monitored_channels)} channel(s)"
                    )

                # Start the bot (Socket Mode)
                tasks.append(asyncio.create_task(bot.start()))
                logger.info("Slack handbook bot started")
            else:
                logger.warning(
                    "Slack bot disabled — query engine not available "
                    "(need both vector store and graph queries)"
                )
        except Exception as e:
            logger.error(f"Failed to start Slack integration: {e}", exc_info=True)
    else:
        logger.info("Slack integration disabled (SLACK_ENABLED=false or missing tokens)")

    if not tasks:
        logger.warning(
            "No background workers are enabled. "
            "Set GOOGLE_DRIVE_ENABLED=true or SLACK_ENABLED=true in .env"
        )
        return

    logger.info(f"Running {len(tasks)} background task(s)")

    # Set up graceful shutdown
    shutdown_event = asyncio.Event()

    def _signal_handler():
        logger.info("Shutdown signal received, stopping workers...")
        shutdown_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _signal_handler)

    # Wait for shutdown signal or task failure
    try:
        done, pending = await asyncio.wait(
            [*tasks, asyncio.create_task(shutdown_event.wait())],
            return_when=asyncio.FIRST_COMPLETED,
        )

        # Cancel remaining tasks
        for task in pending:
            task.cancel()

        # Wait for cancellation to complete
        if pending:
            await asyncio.wait(pending, timeout=10)

    finally:
        # Cleanup
        if graph_builder:
            graph_builder.close()
        if graph_queries:
            graph_queries.close()
        if tracker:
            tracker.close()
        logger.info("Background workers stopped")


def main():
    """Entry point for the background worker process."""
    try:
        asyncio.run(run_workers())
    except KeyboardInterrupt:
        logger.info("Worker interrupted")
        sys.exit(0)


if __name__ == "__main__":
    main()
