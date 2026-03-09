"""Slack bot for querying the engineering knowledge base via mentions and DMs."""

import logging
import re

from slack_bolt.async_app import AsyncApp
from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler

from src.bot.formatters import (
    format_error_blocks,
    format_response_blocks,
    format_welcome_blocks,
)
from src.config import settings
from src.pipeline.query_engine import QueryEngine

logger = logging.getLogger(__name__)


class HandbookBot:
    """Slack bot that answers engineering questions from the knowledge base.

    Handles @mentions in channels and direct messages.
    Uses Socket Mode (no public URL needed).
    """

    def __init__(self, query_engine: QueryEngine):
        self._query_engine = query_engine
        self._app = AsyncApp(
            token=settings.slack_bot_token,
            signing_secret=settings.slack_signing_secret,
        )

        # Register event handlers
        self._app.event("app_mention")(self._handle_mention)
        self._app.event("message")(self._handle_message)

    @property
    def app(self) -> AsyncApp:
        """The underlying Slack Bolt app (for wiring into background worker)."""
        return self._app

    async def start(self):
        """Start the bot in Socket Mode."""
        handler = AsyncSocketModeHandler(self._app, settings.slack_app_token)
        logger.info("Handbook bot starting in Socket Mode...")
        await handler.start_async()

    async def _handle_mention(self, event, say):
        """Respond to @handbook-bot <question> in channels."""
        text = event.get("text", "")

        # Strip the bot mention from the text
        question = re.sub(r"<@\w+>\s*", "", text).strip()

        if not question:
            await say(
                blocks=format_welcome_blocks(),
                thread_ts=event.get("thread_ts", event["ts"]),
            )
            return

        thread_ts = event.get("thread_ts", event["ts"])

        # Show a thinking indicator
        await say(
            text="Searching the knowledge base...",
            thread_ts=thread_ts,
        )

        # Query the knowledge base
        await self._answer_question(question, say, thread_ts)

    async def _handle_message(self, event, say):
        """Respond to direct messages (not channel messages — those go to SlackWatcher)."""
        # Only handle DMs
        if event.get("channel_type") != "im":
            return

        # Ignore bot messages to prevent loops
        if event.get("bot_id") or event.get("subtype") == "bot_message":
            return

        question = event.get("text", "").strip()
        if not question:
            return

        await self._answer_question(question, say, thread_ts=None)

    async def _answer_question(self, question: str, say, thread_ts: str | None):
        """Query the knowledge base and respond with formatted results."""
        try:
            response = self._query_engine.query(question, top_k=5)
            blocks = format_response_blocks(response, question)

            kwargs = {"blocks": blocks, "text": response.answer[:200]}
            if thread_ts:
                kwargs["thread_ts"] = thread_ts

            await say(**kwargs)

        except Exception as e:
            logger.error(f"Query failed for question '{question}': {e}")
            blocks = format_error_blocks(str(e))

            kwargs = {"blocks": blocks, "text": "Error querying knowledge base"}
            if thread_ts:
                kwargs["thread_ts"] = thread_ts

            await say(**kwargs)
