"""Converts Slack messages and threads into Document objects for ingestion."""

import logging
from datetime import datetime

from src.ingestion.pdf_loader import Document

logger = logging.getLogger(__name__)


def slack_thread_to_document(
    messages: list[dict],
    channel_name: str = "unknown-channel",
    thread_ts: str = "",
) -> Document:
    """Convert a list of Slack messages (a thread) into a Document.

    Args:
        messages: List of message dicts with 'user', 'text', 'ts' keys.
        channel_name: Human-readable channel name for metadata.
        thread_ts: Thread timestamp identifier.

    Returns:
        A Document object with the conversation as content.
    """
    lines = []
    for msg in messages:
        username = msg.get("user", "unknown")
        text = msg.get("text", "").strip()
        ts = msg.get("ts", "")

        # Format timestamp if available
        timestamp_str = ""
        if ts:
            try:
                dt = datetime.fromtimestamp(float(ts))
                timestamp_str = f" ({dt.strftime('%Y-%m-%d %H:%M')})"
            except (ValueError, OSError):
                pass

        lines.append(f"[{username}]{timestamp_str}: {text}")

    content = "\n\n".join(lines)

    metadata = {
        "filename": f"slack-thread-{thread_ts}",
        "source": f"slack:{channel_name}:{thread_ts}",
        "type": "slack_thread",
        "channel": channel_name,
        "thread_ts": thread_ts,
        "message_count": len(messages),
    }

    logger.info(
        f"Converted Slack thread ({len(messages)} messages, "
        f"{len(content)} chars) from #{channel_name}"
    )
    return Document(content=content, metadata=metadata)
