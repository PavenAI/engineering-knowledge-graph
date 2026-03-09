"""Tests for the LangGraph ingestion pipeline agent."""

import pytest
from unittest.mock import MagicMock, patch

from src.agents.langgraph_agent import (
    IngestionState,
    build_ingestion_graph,
    chunk_documents_node,
    compile_summary_node,
    load_documents_node,
    route_extraction,
    should_run_cleanup,
)


class TestNodeFunctions:
    def test_load_documents_node(self, tmp_path):
        (tmp_path / "doc.txt").write_text("Plasma confinement in stellarators.")
        state = {"data_dir": str(tmp_path), "errors": []}
        result = load_documents_node(state)
        assert len(result["documents"]) == 1

    def test_load_documents_node_empty_dir(self, tmp_path):
        state = {"data_dir": str(tmp_path), "errors": []}
        result = load_documents_node(state)
        assert len(result["documents"]) == 0

    def test_chunk_documents_node(self, sample_document):
        state = {"documents": [sample_document], "errors": []}
        result = chunk_documents_node(state)
        assert len(result["chunks"]) > 0

    def test_chunk_documents_node_no_docs(self):
        state = {"documents": [], "errors": []}
        result = chunk_documents_node(state)
        assert result["chunks"] == []

    def test_compile_summary_node(self, sample_extraction_result):
        state = {
            "documents": [MagicMock()],
            "chunks": [MagicMock(), MagicMock()],
            "merged_extraction": sample_extraction_result,
            "graph_stats": {"entities_created": 3},
            "vector_count": 2,
            "agent_summary": {"merges": 0},
            "errors": [],
        }
        result = compile_summary_node(state)
        assert result["summary"]["documents_loaded"] == 1
        assert result["summary"]["chunks_created"] == 2
        assert result["summary"]["entities_extracted"] == 3


class TestConditionalEdges:
    @patch("src.agents.langgraph_agent.settings")
    def test_route_extraction_vertex(self, mock_settings):
        mock_settings.use_vertex_ai = True
        assert route_extraction({}) == "extract_llm"

    @patch("src.agents.langgraph_agent.settings")
    def test_route_extraction_local(self, mock_settings):
        mock_settings.use_vertex_ai = False
        assert route_extraction({}) == "extract_local"

    def test_should_run_cleanup_yes(self):
        state = {"graph_stats": {"entities_created": 5}}
        assert should_run_cleanup(state) == "cleanup"

    def test_should_run_cleanup_no(self):
        state = {"graph_stats": {"entities_created": 0}}
        assert should_run_cleanup(state) == "summarize"

    def test_should_run_cleanup_empty_stats(self):
        state = {"graph_stats": {}}
        assert should_run_cleanup(state) == "summarize"


class TestGraphCompilation:
    def test_graph_compiles_without_services(self):
        graph = build_ingestion_graph(
            graph_builder=None,
            graph_queries=None,
            vector_store=None,
            enable_checkpointing=False,
        )
        assert graph is not None

    def test_graph_compiles_with_mocked_services(self):
        graph = build_ingestion_graph(
            graph_builder=MagicMock(),
            graph_queries=MagicMock(),
            vector_store=MagicMock(),
            enable_checkpointing=True,
        )
        assert graph is not None
