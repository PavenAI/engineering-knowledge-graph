"""Tests for the Slack bot module."""

import pytest
from unittest.mock import MagicMock, patch


class TestFormatAnswerBlocks:
    def test_formats_basic_answer(self):
        from src.slack.bot import format_answer_blocks

        result = {
            "answer": "Plasma confinement is the fundamental challenge of fusion energy.",
            "sources": [
                {"metadata": {"filename": "plasma.txt"}, "score": 0.95},
                {"metadata": {"filename": "fusion.txt"}, "score": 0.82},
            ],
            "graph_context": [
                {"name": "plasma confinement", "type": "concept"},
                {"name": "stellarator", "type": "device"},
            ],
        }
        blocks = format_answer_blocks(result)
        assert len(blocks) == 3  # answer + sources + context
        assert "Plasma confinement" in blocks[0]["text"]["text"]

    def test_handles_empty_result(self):
        from src.slack.bot import format_answer_blocks

        blocks = format_answer_blocks({})
        assert len(blocks) >= 1
        assert "No answer available" in blocks[0]["text"]["text"]

    def test_handles_no_sources(self):
        from src.slack.bot import format_answer_blocks

        result = {"answer": "Test answer", "sources": [], "graph_context": []}
        blocks = format_answer_blocks(result)
        assert len(blocks) == 1  # just the answer

    def test_limits_sources_to_five(self):
        from src.slack.bot import format_answer_blocks

        sources = [
            {"metadata": {"filename": f"doc{i}.txt"}, "score": 0.9 - i * 0.05}
            for i in range(10)
        ]
        result = {"answer": "Answer", "sources": sources, "graph_context": []}
        blocks = format_answer_blocks(result)
        # Sources block should exist
        assert len(blocks) == 2
        # Should contain max 5 source entries
        source_text = blocks[1]["text"]["text"]
        assert source_text.count("_doc") <= 5


class TestSlackCommands:
    @patch("src.slack.bot.httpx")
    def test_handle_stats(self, mock_httpx):
        from src.slack.bot import _handle_stats

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "healthy",
            "services": {
                "neo4j": True,
                "neo4j_stats": {"nodes": 42, "relationships": 18},
                "vector_store_count": 100,
                "vertex_ai": False,
            },
        }
        mock_response.raise_for_status = MagicMock()
        mock_httpx.get.return_value = mock_response

        say = MagicMock()
        _handle_stats(say)
        say.assert_called_once()
        msg = say.call_args[0][0]
        assert "42" in msg
        assert "18" in msg

    @patch("src.slack.bot.httpx")
    def test_handle_query(self, mock_httpx):
        from src.slack.bot import _handle_query

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "answer": "Stellarators use magnetic confinement.",
            "sources": [],
            "graph_context": [],
        }
        mock_response.raise_for_status = MagicMock()
        mock_httpx.get.return_value = mock_response

        say = MagicMock()
        _handle_query(say, "What is a stellarator?")
        say.assert_called_once()

    @patch("src.slack.bot.httpx")
    def test_handle_search_no_results(self, mock_httpx):
        from src.slack.bot import _handle_search

        mock_response = MagicMock()
        mock_response.json.return_value = {"results": []}
        mock_response.raise_for_status = MagicMock()
        mock_httpx.get.return_value = mock_response

        say = MagicMock()
        _handle_search(say, "nonexistent")
        say.assert_called_once()
        assert "No entities found" in say.call_args[0][0]

    @patch("src.slack.bot.httpx")
    def test_handle_ingest(self, mock_httpx):
        from src.slack.bot import _handle_ingest

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "documents_loaded": 7,
            "chunks_created": 35,
            "entities_extracted": 50,
            "relationships_extracted": 30,
        }
        mock_response.raise_for_status = MagicMock()
        mock_httpx.post.return_value = mock_response

        say = MagicMock()
        _handle_ingest(say)
        # First call: "Starting...", second call: results
        assert say.call_count == 2


class TestSlackMain:
    @patch("src.slack.bot.settings")
    def test_main_exits_without_token(self, mock_settings):
        mock_settings.slack_bot_token = ""
        mock_settings.slack_app_token = ""

        from src.slack.bot import main

        # Should exit gracefully without raising
        main()
