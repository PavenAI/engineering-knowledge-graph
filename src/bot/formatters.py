"""Slack Block Kit formatters for knowledge base query responses."""

import logging

logger = logging.getLogger(__name__)


def format_response_blocks(response, question: str) -> list[dict]:
    """Convert a QueryResponse into Slack Block Kit blocks.

    Args:
        response: QueryResponse from the query engine.
        question: The original question asked.

    Returns:
        List of Slack Block Kit block dicts.
    """
    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": "Engineering Handbook",
                "emoji": True,
            },
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                # Slack blocks have a 3000 char limit per text field
                "text": response.answer[:3000] if response.answer else "_No answer available._",
            },
        },
    ]

    # Add sources section
    if response.sources:
        blocks.append({"type": "divider"})

        source_lines = ["*Sources:*"]
        for s in response.sources[:5]:
            metadata = s if isinstance(s, dict) else s.to_dict()
            filename = metadata.get("metadata", {}).get("filename", "unknown")
            score = metadata.get("score", 0)
            source_type = metadata.get("metadata", {}).get("source_type", "")
            label = f"`{filename}`"
            if source_type:
                label += f" ({source_type})"
            source_lines.append(f"  - {label} — {score:.0%} match")

        blocks.append(
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": "\n".join(source_lines)},
            }
        )

    # Add graph context summary
    if response.graph_context:
        entity_names = []
        for item in response.graph_context[:8]:
            name = item.get("name", "?") if isinstance(item, dict) else str(item)
            entity_names.append(name)

        if entity_names:
            blocks.append(
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": f"Related entities: {', '.join(entity_names)}",
                        }
                    ],
                }
            )

    return blocks


def format_error_blocks(error_message: str) -> list[dict]:
    """Format an error message as Slack blocks."""
    return [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"Sorry, I encountered an error:\n```{error_message[:500]}```",
            },
        }
    ]


def format_welcome_blocks() -> list[dict]:
    """Format a welcome message when the bot is mentioned without a question."""
    return [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    "Hi! I'm the Engineering Handbook bot. "
                    "Ask me anything about our engineering knowledge base.\n\n"
                    "*Examples:*\n"
                    "- _What is plasma confinement?_\n"
                    "- _How does the stellarator optimization work?_\n"
                    "- _What are the key MHD stability parameters?_"
                ),
            },
        }
    ]
