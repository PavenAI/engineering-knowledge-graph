"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    def test_health_returns_200(self):
        with patch("src.api.main.graph_builder", None), \
             patch("src.api.main.graph_queries", None), \
             patch("src.api.main.vector_store", None), \
             patch("src.api.main.query_engine", None):
            from src.api.main import app
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert "status" in data
            assert "services" in data

    def test_health_with_working_services(self):
        mock_builder = MagicMock()
        mock_builder.get_stats.return_value = {"nodes": 10, "relationships": 5}
        mock_vs = MagicMock()
        mock_vs.count.return_value = 50

        with patch("src.api.main.graph_builder", mock_builder), \
             patch("src.api.main.vector_store", mock_vs), \
             patch("src.api.main.graph_queries", MagicMock()), \
             patch("src.api.main.query_engine", MagicMock()):
            from src.api.main import app
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/health")
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            assert data["services"]["neo4j"] is True


class TestQueryEndpoint:
    def test_query_returns_503_when_no_engine(self):
        with patch("src.api.main.query_engine", None):
            from src.api.main import app
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/query?q=test")
            assert response.status_code == 503

    def test_query_returns_result(self):
        mock_response = MagicMock()
        mock_response.answer = "Plasma confinement is..."
        mock_response.sources = [{"text": "source", "score": 0.9}]
        mock_response.graph_context = [{"name": "plasma", "type": "concept"}]

        mock_engine = MagicMock()
        mock_engine.query.return_value = mock_response

        with patch("src.api.main.query_engine", mock_engine):
            from src.api.main import app
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/query?q=What+is+plasma+confinement")
            assert response.status_code == 200
            data = response.json()
            assert "answer" in data
            assert data["answer"] == "Plasma confinement is..."


class TestGraphEndpoint:
    def test_graph_returns_503_when_no_neo4j(self):
        with patch("src.api.main.graph_queries", None):
            from src.api.main import app
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/graph")
            assert response.status_code == 503


class TestIngestEndpoint:
    def test_ingest_returns_503_when_no_extractor(self):
        with patch("src.api.main.entity_extractor", None):
            from src.api.main import app
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/ingest")
            assert response.status_code == 503
