"""Tests for structured (section-aware) chunking."""

from src.ingestion.pdf_loader import Document
from src.ingestion.text_chunker import (
    _detect_sections,
    _is_header,
    chunk_document_structured,
    chunk_documents_auto,
)


class TestIsHeader:
    def test_markdown_h1(self):
        is_hdr, level = _is_header("# Introduction")
        assert is_hdr is True
        assert level == 1

    def test_markdown_h2(self):
        is_hdr, level = _is_header("## Methods")
        assert is_hdr is True
        assert level == 2

    def test_markdown_h3(self):
        is_hdr, level = _is_header("### Results and Discussion")
        assert is_hdr is True
        assert level == 3

    def test_numbered_section_1(self):
        is_hdr, level = _is_header("1. Introduction")
        assert is_hdr is True
        assert level == 1

    def test_numbered_section_2_1(self):
        is_hdr, level = _is_header("2.1. Methods")
        assert is_hdr is True
        assert level == 2

    def test_all_caps_header(self):
        is_hdr, level = _is_header("PLASMA CONFINEMENT")
        assert is_hdr is True
        assert level == 1

    def test_all_caps_too_short(self):
        is_hdr, level = _is_header("MHD")
        assert is_hdr is False

    def test_named_section_abstract(self):
        is_hdr, level = _is_header("Abstract")
        assert is_hdr is True

    def test_named_section_introduction(self):
        is_hdr, level = _is_header("Introduction")
        assert is_hdr is True

    def test_named_section_conclusion(self):
        is_hdr, level = _is_header("Conclusion")
        assert is_hdr is True

    def test_regular_text_not_header(self):
        is_hdr, _ = _is_header("The plasma confinement time is measured in seconds.")
        assert is_hdr is False

    def test_empty_line_not_header(self):
        is_hdr, _ = _is_header("")
        assert is_hdr is False

    def test_very_long_line_not_header(self):
        is_hdr, _ = _is_header("A" * 201)
        assert is_hdr is False


class TestDetectSections:
    def test_detects_markdown_sections(self):
        text = """# Title
Some intro text.

## Methods
Method description here.

## Results
Results description here."""

        sections = _detect_sections(text)
        assert len(sections) == 3
        assert sections[0]["title"] == "# Title"
        assert sections[1]["title"] == "## Methods"
        assert sections[2]["title"] == "## Results"

    def test_detects_numbered_sections(self):
        text = """1. Introduction
This is the introduction.

2. Methods
These are the methods."""

        sections = _detect_sections(text)
        assert len(sections) == 2
        assert "Introduction" in sections[0]["title"]
        assert "Methods" in sections[1]["title"]

    def test_no_headers_returns_single_section(self):
        text = "Just a plain text paragraph with no headers at all."
        sections = _detect_sections(text)
        assert len(sections) == 1
        assert sections[0]["title"] == ""

    def test_preserves_content_between_headers(self):
        text = """# Section A
Content of section A here.
More content.

# Section B
Content of section B."""

        sections = _detect_sections(text)
        assert "Content of section A" in sections[0]["content"]
        assert "Content of section B" in sections[1]["content"]


class TestChunkDocumentStructured:
    def test_empty_document_returns_empty(self):
        doc = Document(content="", metadata={"filename": "empty.txt"})
        chunks = chunk_document_structured(doc)
        assert chunks == []

    def test_whitespace_only_returns_empty(self):
        doc = Document(content="   \n\n  ", metadata={"filename": "ws.txt"})
        chunks = chunk_document_structured(doc)
        assert chunks == []

    def test_no_headers_falls_back_to_basic(self):
        doc = Document(
            content="Just plain text without any headers.",
            metadata={"filename": "plain.txt"},
        )
        chunks = chunk_document_structured(doc)
        assert len(chunks) == 1
        assert chunks[0].metadata["filename"] == "plain.txt"

    def test_sections_get_section_title_metadata(self):
        text = """# Plasma Confinement
Overview of plasma confinement methods.

## Tokamaks
Tokamak description with toroidal magnetic fields.

## Stellarators
Stellarator description with helical coils."""

        doc = Document(content=text, metadata={"filename": "physics.md"})
        chunks = chunk_document_structured(doc)

        assert len(chunks) >= 2
        # Check that section titles are in metadata
        titles = [c.metadata.get("section_title", "") for c in chunks]
        assert any("Tokamak" in t for t in titles)
        assert any("Stellarator" in t for t in titles)

    def test_document_title_set(self):
        text = """# Main Title
Some intro.

## Section Two
More content here."""

        doc = Document(content=text, metadata={"filename": "doc.md"})
        chunks = chunk_document_structured(doc)

        for chunk in chunks:
            assert chunk.metadata.get("document_title") == "# Main Title"

    def test_small_sections_kept_whole(self):
        text = """# Title
Short intro.

## Section A
Short section A content.

## Section B
Short section B content."""

        doc = Document(content=text, metadata={"filename": "short.md"})
        chunks = chunk_document_structured(doc, chunk_size=5000)

        # Each section should be a single chunk since they're all small
        assert len(chunks) >= 2

    def test_large_section_gets_subchunked(self):
        long_section = "A " * 600  # ~1200 chars
        text = f"""# Title
Short intro.

## Long Section
{long_section}

## Short Section
Brief content."""

        doc = Document(content=text, metadata={"filename": "mixed.md"})
        chunks = chunk_document_structured(doc, chunk_size=500)

        # The long section should be split into multiple chunks
        assert len(chunks) >= 3

    def test_total_chunks_metadata_correct(self):
        text = """# Title
Intro.

## A
Section A.

## B
Section B."""

        doc = Document(content=text, metadata={"filename": "test.md"})
        chunks = chunk_document_structured(doc)

        for chunk in chunks:
            assert chunk.metadata["total_chunks"] == len(chunks)


class TestChunkDocumentsAuto:
    def test_basic_mode(self):
        docs = [
            Document(content="Simple text content.", metadata={"filename": "a.txt"})
        ]
        chunks = chunk_documents_auto(docs, structured=False)
        assert len(chunks) == 1

    def test_structured_mode_with_headers(self):
        docs = [
            Document(
                content="# Title\nIntro.\n\n## Section\nContent.",
                metadata={"filename": "b.md"},
            )
        ]
        chunks = chunk_documents_auto(docs, structured=True)
        assert len(chunks) >= 1

    def test_structured_mode_without_headers_falls_back(self):
        docs = [
            Document(
                content="No headers here, just text.",
                metadata={"filename": "c.txt"},
            )
        ]
        chunks = chunk_documents_auto(docs, structured=True)
        assert len(chunks) == 1

    def test_multiple_documents(self):
        docs = [
            Document(content="Doc one text.", metadata={"filename": "1.txt"}),
            Document(content="Doc two text.", metadata={"filename": "2.txt"}),
        ]
        chunks = chunk_documents_auto(docs, structured=False)
        assert len(chunks) == 2
