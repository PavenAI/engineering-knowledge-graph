"""Tests for the document loading module."""

import pytest

from src.ingestion.pdf_loader import Document, load_documents, load_text_file


class TestLoadDocuments:
    def test_loads_txt_files(self, tmp_path):
        (tmp_path / "doc.txt").write_text("Hello world")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0].content == "Hello world"
        assert docs[0].metadata["filename"] == "doc.txt"
        assert docs[0].metadata["type"] == "text"

    def test_loads_md_files(self, tmp_path):
        (tmp_path / "readme.md").write_text("# Title\nContent here")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 1
        assert docs[0].metadata["type"] == "text"

    def test_skips_unsupported_extensions(self, tmp_path):
        (tmp_path / "image.png").write_bytes(b"\x89PNG")
        (tmp_path / "data.csv").write_text("a,b,c")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 0

    def test_skips_empty_files(self, tmp_path):
        (tmp_path / "empty.txt").write_text("")
        (tmp_path / "whitespace.txt").write_text("   ")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 0

    def test_loads_multiple_files_sorted(self, tmp_path):
        (tmp_path / "b_doc.txt").write_text("Document B")
        (tmp_path / "a_doc.txt").write_text("Document A")
        docs = load_documents(str(tmp_path))
        assert len(docs) == 2
        assert docs[0].metadata["filename"] == "a_doc.txt"

    def test_empty_directory(self, tmp_path):
        docs = load_documents(str(tmp_path))
        assert docs == []


class TestLoadTextFile:
    def test_reads_file_content(self, tmp_path):
        path = tmp_path / "test.txt"
        path.write_text("Test content")
        assert load_text_file(str(path)) == "Test content"


class TestDocumentDataclass:
    def test_default_metadata(self):
        doc = Document(content="text")
        assert doc.metadata == {}
