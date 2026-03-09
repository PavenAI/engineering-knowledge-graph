"""Slack channel watcher — monitors engineering channels and ingests conversations."""

import asyncio
import hashlib
import logging
import time

from slack_bolt.async_app import AsyncApp
from slack_sdk.web.async_client import AsyncWebClient

from src.ingestion.coordinator import IngestionCoordinator
from src.state.models import IngestionEvent, SourceType

logger = logging.getLogger(__name__)

# Message subtypes to ignore (non-content messages)
IGNORED_SUBTYPES = {
    "bot_message",
    "channel_join",
    "channel_leave",
    "channel_topic",
    "channel_purpose",
    "channel_name",
    "channel_archive",
    "channel_unarchive",
    "file_share",  # Handle files separately via Drive
}

# Minimum message length to consider for ingestion
MIN_MESSAGE_LENGTH = 30

# Minimum thread size (messages) before flushing
MIN_THREAD_SIZE = 2

# How long to wait (seconds) after last message before flushing a thread
THREAD_IDLE_SECONDS = 300  # 5 minutes


class SlackWatcher:
    """Monitors Slack channels for engineering discussions and ingests them as knowledge.

    Buffers messages by thread and flushes complete threads as documents.
    Single substantial top-level messages (>200 chars) are ingested immediately.
    """

    def __init__(
        self,
        app: AsyncApp,
        coordinator: IngestionCoordinator,
        monitored_channels: list[str],
    ):
        self._app = app
        self._coordinator = coordinator
        self._channels = set(monitored_channels)

        # Buffer: key = "channel:thread_ts" -> list of message dicts
        self._thread_buffer: dict[str, list[dict]] = {}
        self._thread_last_activity: dict[str, float] = {}

        # User name cache
        self._user_cache: dict[str, str] = {}

        # Register the message event handler
        app.event("message")(self._handle_message)

    async def _handle_message(self, event, say):
        """Accumulate messages from monitored channels."""
        channel = event.get("channel", "")
        if channel not in self._channels:
            return

        subtype = event.get("subtype", "")
        if subtype in IGNORED_SUBTYPES:
            return

        # Ignore bot messages
        if event.get("bot_id"):
            return

        text = event.get("text", "").strip()
        if len(text) < MIN_MESSAGE_LENGTH:
            return

        # Determine thread key
        thread_ts = event.get("thread_ts", event.get("ts"))
        buffer_key = f"{channel}:{thread_ts}"

        message = {
            "user": event.get("user", "unknown"),
            "text": text,
            "ts": event.get("ts"),
            "thread_ts": thread_ts,
        }

        self._thread_buffer.setdefault(buffer_key, []).append(message)
        self._thread_last_activity[buffer_key] = time.time()

        # If this is a substantial standalone message (not a thread reply), ingest immediately
        is_standalone = event.get("thread_ts") is None and len(text) > 200
        if is_standalone and len(self._thread_buffer[buffer_key]) == 1:
            # Mark for immediate flush — the flush loop will pick it up
            self._thread_last_activity[buffer_key] = 0

    async def flush_loop(self, interval: int = 60):
        """Periodically check for threads ready to be flushed and ingest them.

        A thread is ready when:
        - It has at least MIN_THREAD_SIZE messages AND has been idle for THREAD_IDLE_SECONDS
        - OR it's a substantial standalone message marked for immediate flush
        """
        logger.info(f"Slack watcher flush loop started (interval={interval}s)")

        while True:
            try:
                await self._flush_ready_threads()
            except Exception as e:
                logger.error(f"Slack flush error: {e}", exc_info=True)

            await asyncio.sleep(interval)

    async def _flush_ready_threads(self):
        """Check all buffered threads and ingest those that are ready."""
        now = time.time()
        keys_to_flush = []

        for key, messages in self._thread_buffer.items():
            last_activity = self._thread_last_activity.get(key, now)
            idle_time = now - last_activity

            is_idle_enough = idle_time >= THREAD_IDLE_SECONDS
            has_enough_messages = len(messages) >= MIN_THREAD_SIZE
            is_immediate = last_activity == 0  # Marked for immediate flush

            if (has_enough_messages and is_idle_enough) or is_immediate:
                keys_to_flush.append(key)

        for key in keys_to_flush:
            messages = self._thread_buffer.pop(key)
            self._thread_last_activity.pop(key, None)
            await self._ingest_thread(key, messages)

    async def _ingest_thread(self, key: str, messages: list[dict]):
        """Convert a thread's messages into a document and ingest it."""
        channel_id, thread_ts = key.split(":", 1)

        # Resolve user names
        resolved_messages = []
        for msg in messages:
            username = await self._resolve_user(msg["user"])
            resolved_messages.append(
                f"[{username}]: {msg['text']}"
            )

        conversation_text = "\n\n".join(resolved_messages)
        content_hash = hashlib.sha256(conversation_text.encode()).hexdigest()

        source_id = f"slack:{channel_id}:{thread_ts}"

        event = IngestionEvent(
            source_type=SourceType.SLACK,
            source_id=source_id,
            filename=f"slack-thread-{thread_ts}",
            content=conversation_text.encode("utf-8"),
            content_hash=content_hash,
            is_update=False,
            metadata={
                "channel": channel_id,
                "thread_ts": thread_ts,
                "message_count": len(messages),
                "source": "slack",
            },
        )

        try:
            result = self._coordinator.ingest_event(event)
            logger.info(
                f"Ingested Slack thread {source_id} "
                f"({len(messages)} messages): {result}"
            )
        except Exception as e:
            logger.error(f"Failed to ingest Slack thread {source_id}: {e}")

    async def _resolve_user(self, user_id: str) -> str:
        """Resolve a Slack user ID to a display name (cached)."""
        if user_id in self._user_cache:
            return self._user_cache[user_id]

        try:
            client: AsyncWebClient = self._app.client
            result = await client.users_info(user=user_id)
            user_info = result["user"]
            name = (
                user_info.get("real_name")
                or user_info.get("name")
                or user_id
            )
            self._user_cache[user_id] = name
            return name
        except Exception:
            self._user_cache[user_id] = user_id
            return user_id
