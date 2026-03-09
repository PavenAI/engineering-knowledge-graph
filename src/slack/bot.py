"""Slack bot for the Engineering Knowledge Graph.

Provides slash commands and event handlers for interacting with the
knowledge graph directly from Slack.

Run with:
    python -m src.slack

Requires environment variables:
    SLACK_BOT_TOKEN  - xoxb-... Bot User OAuth Token
    SLACK_APP_TOKEN  - xapp-... App-Level Token (for Socket Mode)
    SLACK_CHANNEL_ID - Channel to monitor for auto-ingestion of shared files
"""

import logging
import re

import httpx

from src.config import settings

logger = logging.getLogger(__name__)

API_BASE = f"http://localhost:{settings.api_port}"


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------

def format_answer_blocks(result: dict) -> list[dict]:
    """Format a RAG query result into Slack Block Kit blocks."""
    blocks = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Answer:*\n{result.get('answer', 'No answer available.')}",
            },
        },
    ]

    sources = result.get("sources", [])
    if sources:
        source_lines = "\n".join(
            f"  - _{s.get('metadata', {}).get('filename', '?')}_ "
            f"({s.get('score', 0):.0%} match)"
            for s in sources[:5]
        )
        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": f"*Sources:*\n{source_lines}"},
        })

    graph_ctx = result.get("graph_context", [])
    if graph_ctx:
        entities = ", ".join(f"`{e.get('name', '?')}`" for e in graph_ctx[:8])
        blocks.append({
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": f"Graph entities: {entities}"}],
        })

    return blocks


# ---------------------------------------------------------------------------
# Command / Event Handlers (standalone functions, registered at app creation)
# ---------------------------------------------------------------------------

def _handle_query(say, question: str):
    """Execute a RAG query and post results."""
    try:
        r = httpx.get(f"{API_BASE}/query", params={"q": question}, timeout=60)
        r.raise_for_status()
        result = r.json()
        say(blocks=format_answer_blocks(result), text=result.get("answer", ""))
    except Exception as e:
        logger.error(f"Query failed: {e}")
        say(f"Query failed: {e}")


def _handle_search(say, term: str):
    """Search entities and post results."""
    try:
        r = httpx.get(f"{API_BASE}/graph/search", params={"q": term}, timeout=30)
        r.raise_for_status()
        data = r.json()
        results = data.get("results", [])
        if not results:
            say(f"No entities found matching '{term}'.")
            return
        lines = []
        for entity in results[:10]:
            neighbors = entity.get("neighbors", [])
            neighbor_str = ", ".join(
                f"{n['relation']} -> {n['name']}" for n in neighbors[:3]
            )
            lines.append(
                f"  `{entity['name']}` ({entity.get('type', '?')}): "
                f"{neighbor_str or 'no connections'}"
            )
        say(f"*Found {len(results)} entities:*\n" + "\n".join(lines))
    except Exception as e:
        logger.error(f"Search failed: {e}")
        say(f"Search failed: {e}")


def _handle_stats(say):
    """Fetch and post graph statistics."""
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=10)
        r.raise_for_status()
        health = r.json()
        services = health.get("services", {})
        stats = services.get("neo4j_stats", {})
        vec_count = services.get("vector_store_count", 0)
        say(
            f"*Knowledge Graph Stats:*\n"
            f"  Nodes: {stats.get('nodes', 0)} | "
            f"Edges: {stats.get('relationships', 0)} | "
            f"Vectors: {vec_count}\n"
            f"  Neo4j: {'online' if services.get('neo4j') else 'offline'} | "
            f"Vertex AI: {'on' if services.get('vertex_ai') else 'off'}"
        )
    except Exception as e:
        logger.error(f"Stats failed: {e}")
        say(f"Stats failed: {e}")


def _handle_ingest(say):
    """Trigger document ingestion pipeline."""
    say("Starting document ingestion pipeline...")
    try:
        r = httpx.post(f"{API_BASE}/ingest", timeout=120)
        r.raise_for_status()
        data = r.json()
        say(
            f"*Ingestion complete:*\n"
            f"  Documents: {data['documents_loaded']} | "
            f"Chunks: {data['chunks_created']} | "
            f"Entities: {data['entities_extracted']} | "
            f"Relationships: {data['relationships_extracted']}"
        )
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        say(f"Ingestion failed: {e}")


# ---------------------------------------------------------------------------
# App Factory
# ---------------------------------------------------------------------------

def create_app(token: str) -> "App":
    """Create and configure the Slack Bolt App with all handlers registered."""
    from slack_bolt import App as SlackApp

    app = SlackApp(token=token)

    @app.command("/kg")
    def handle_kg_command(ack, say, command):
        """Handle the /kg slash command with subcommands."""
        ack()
        text = command.get("text", "").strip()

        if not text:
            say(
                "Usage: `/kg query <question>` | `/kg search <term>` "
                "| `/kg stats` | `/kg ingest`"
            )
            return

        parts = text.split(" ", 1)
        subcommand = parts[0].lower()
        args = parts[1] if len(parts) > 1 else ""

        if subcommand == "query" and args:
            _handle_query(say, args)
        elif subcommand == "search" and args:
            _handle_search(say, args)
        elif subcommand == "stats":
            _handle_stats(say)
        elif subcommand == "ingest":
            _handle_ingest(say)
        else:
            say(
                "Unknown subcommand. Usage: `/kg query <question>` | "
                "`/kg search <term>` | `/kg stats` | `/kg ingest`"
            )

    @app.event("message")
    def handle_message(event, say):
        """Handle direct messages and @mentions for conversational queries."""
        text = event.get("text", "")
        thread_ts = event.get("thread_ts") or event.get("ts")

        if event.get("channel_type") != "im" and not re.search(r"<@\w+>", text):
            return

        clean_text = re.sub(r"<@\w+>", "", text).strip()
        if not clean_text:
            return

        try:
            r = httpx.get(f"{API_BASE}/query", params={"q": clean_text}, timeout=60)
            r.raise_for_status()
            result = r.json()
            say(
                blocks=format_answer_blocks(result),
                text=result.get("answer", ""),
                thread_ts=thread_ts,
            )
        except Exception as e:
            logger.error(f"Message query failed: {e}")
            say(f"Query failed: {e}", thread_ts=thread_ts)

    @app.event("file_shared")
    def handle_file_shared(event, say, client):
        """Auto-ingest documents shared in the monitored channel."""
        file_id = event.get("file_id")
        channel_id = event.get("channel_id")

        if channel_id != settings.slack_channel_id:
            return

        try:
            file_info = client.files_info(file=file_id)
            file_data = file_info["file"]
            filename = file_data.get("name", "unknown")
            mimetype = file_data.get("mimetype", "")

            if not (
                mimetype.startswith("text/")
                or mimetype == "application/pdf"
                or filename.endswith((".txt", ".md", ".pdf"))
            ):
                return

            say(f"Ingesting shared file: `{filename}`...")

            url = file_data.get("url_private_download")
            headers = {"Authorization": f"Bearer {settings.slack_bot_token}"}
            download = httpx.get(url, headers=headers, timeout=30)

            files = {"files": (filename, download.content)}
            r = httpx.post(f"{API_BASE}/ingest", files=files, timeout=120)
            r.raise_for_status()
            data = r.json()

            say(
                f"Ingested `{filename}`:\n"
                f"  Entities: {data['entities_extracted']} | "
                f"Relationships: {data['relationships_extracted']}"
            )
        except Exception as e:
            logger.error(f"File ingestion failed: {e}")
            say(f"Failed to ingest file: {e}")

    return app


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    """Start the Slack bot in Socket Mode."""
    from slack_bolt.adapter.socket_mode import SocketModeHandler

    logging.basicConfig(level=logging.INFO)

    if not settings.slack_bot_token:
        logger.error("SLACK_BOT_TOKEN not set. Cannot start Slack bot.")
        return
    if not settings.slack_app_token:
        logger.error("SLACK_APP_TOKEN not set. Cannot start Slack bot in Socket Mode.")
        return

    app = create_app(settings.slack_bot_token)

    logger.info("Starting Slack bot in Socket Mode...")
    handler = SocketModeHandler(app, settings.slack_app_token)
    handler.start()
