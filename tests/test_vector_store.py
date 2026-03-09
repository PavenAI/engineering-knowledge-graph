"""Tests for the vector store (with mocked ChromaDB)."""

import pytest
from unittest.mock import MagicMock, patch

from src.ingestion.text_chunker import Chunk
from src.vector.bm25_index import BM25Index
from src.vector.vector_store import SearchResult, VectorStore


class TestSearchResult:
    def test_to_dict(self):
        sr = SearchResult(chunk_text="Plasma confinement text", metadata={"filename": "a.txt"}, score=0.95)
        d = sr.to_dict()
        assert d["text"] == "Plasma confinement text"
        assert d["metadata"]["filename"] == "a.txt"
        assert d["score"] == 0.95

    def test_stores_attributes(self):
        sr = SearchResult(chunk_text="text", metadata={}, score=0.5)
        assert sr.chunk_text == "text"
        assert sr.score == 0.5


class TestVectorStore:
    @patch("src.vector.vector_store.chromadb")
    def test_add_chunks(self, mock_chromadb, mock_embedding_service):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chromadb.PersistentClient.return_value = mock_client

        store = VectorStore.__new__(VectorStore)
        store._embedding_service = mock_embedding_service
        store._client = mock_client
        store._collection = mock_collection
        store._bm25_index = BM25Index()

        chunks = [
            Chunk(text="Test chunk 1", chunk_id="c1"),
            Chunk(text="Test chunk 2", chunk_id="c2"),
        ]
        count = store.add_chunks(chunks)
        assert count == 2
        mock_collection.upsert.assert_called_once()

    @patch("src.vector.vector_store.chromadb")
    def test_add_empty_chunks_returns_zero(self, mock_chromadb, mock_embedding_service):
        store = VectorStore.__new__(VectorStore)
        store._embedding_service = mock_embedding_service
        assert store.add_chunks([]) == 0

    @patch("src.vector.vector_store.chromadb")
    def test_search_empty_store_returns_empty(self, mock_chromadb, mock_embedding_service):
        mock_client = MagicMock()
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_client.get_or_create_collection.return_value = mock_collection
        mock_chromadb.PersistentClient.return_value = mock_client

        store = VectorStore.__new__(VectorStore)
        store._embedding_service = mock_embedding_service
        store._client = mock_client
        store._collection = mock_collection

        results = store.search("test query")
        assert results == []
