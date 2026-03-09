"""Tests for the text chunking module."""

import pytest

from src.ingestion.pdf_loader import Document
from src.ingestion.text_chunker import Chunk, chunk_document, chunk_documents


class TestChunkDocument:
    def test_empty_document_returns_empty_list(self):
        doc = Document(content="", metadata={})
        assert chunk_document(doc) == []

    def test_whitespace_only_returns_empty_list(self):
        doc = Document(content="   \n\n  ", metadata={})
        assert chunk_document(doc) == []

    def test_short_document_returns_single_chunk(self):
        doc = Document(content="Short text about plasma.", metadata={"filename": "test.txt"})
        chunks = chunk_document(doc, chunk_size=1000)
        assert len(chunks) == 1
        assert chunks[0].text == "Short text about plasma."

    def test_chunk_ids_are_unique(self, sample_document):
        chunks = chunk_document(sample_document, chunk_size=80, chunk_overlap=10)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_metadata_preserved_and_enriched(self, sample_document):
        chunks = chunk_document(sample_document, chunk_size=80)
        for chunk in chunks:
            assert chunk.metadata["filename"] == "test_doc.txt"
            assert "chunk_index" in chunk.metadata
            assert "total_chunks" in chunk.metadata

    def test_long_document_is_split(self):
        doc = Document(content="word " * 500, metadata={})
        chunks = chunk_document(doc, chunk_size=100, chunk_overlap=0)
        assert len(chunks) > 1


class TestChunkDocuments:
    def test_aggregates_multiple_documents(self):
        docs = [
            Document(content="First document about stellarators.", metadata={"filename": "a.txt"}),
            Document(content="Second document about tokamaks.", metadata={"filename": "b.txt"}),
        ]
        chunks = chunk_documents(docs, chunk_size=1000)
        assert len(chunks) == 2

    def test_empty_list_returns_empty(self):
        assert chunk_documents([], chunk_size=1000) == []


class TestChunkDataclass:
    def test_auto_generates_chunk_id(self):
        chunk = Chunk(text="Some text")
        assert chunk.chunk_id != ""
        assert len(chunk.chunk_id) == 16

    def test_respects_provided_chunk_id(self):
        chunk = Chunk(text="Some text", chunk_id="custom_id")
        assert chunk.chunk_id == "custom_id"
