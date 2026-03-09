"""Text chunking with recursive character splitting and overlap."""

import hashlib
import logging
import re
from dataclasses import dataclass, field

from src.ingestion.pdf_loader import Document
from src.vector.text_preprocessor import preprocess_for_embedding

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """Represents a document chunk with text, metadata, and a unique ID."""

    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = hashlib.sha256(self.text.encode()).hexdigest()[:16]


def chunk_document(
    doc: Document,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    """Split a document into overlapping chunks.

    Uses recursive character splitting: tries to split on paragraph breaks first,
    then sentences, then words, to preserve semantic coherence.

    Args:
        doc: The document to chunk.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of Chunk objects.
    """
    text = doc.content.strip()
    if not text:
        return []

    separators = ["\n\n", "\n", ". ", " "]
    raw_chunks = _recursive_split(text, separators, chunk_size)

    # Apply overlap between consecutive chunks
    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        if not chunk_text.strip():
            continue

        # Add overlap from previous chunk
        if i > 0 and chunk_overlap > 0:
            prev = raw_chunks[i - 1]
            overlap_text = prev[-chunk_overlap:]
            chunk_text = overlap_text + chunk_text

        metadata = {
            **doc.metadata,
            "chunk_index": i,
            "total_chunks": len(raw_chunks),
        }

        clean_text = preprocess_for_embedding(chunk_text.strip())
        chunks.append(Chunk(text=clean_text, metadata=metadata))

    logger.info(
        f"Chunked '{doc.metadata.get('filename', 'unknown')}' "
        f"into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})"
    )
    return chunks


def _recursive_split(
    text: str,
    separators: list[str],
    chunk_size: int,
) -> list[str]:
    """Recursively split text using a hierarchy of separators."""
    if len(text) <= chunk_size:
        return [text]

    # Try each separator in order of preference
    for sep in separators:
        if sep in text:
            parts = text.split(sep)
            result = []
            current = ""

            for part in parts:
                candidate = current + sep + part if current else part
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        result.append(current)
                    # If a single part exceeds chunk_size, split it further
                    if len(part) > chunk_size:
                        remaining_seps = separators[separators.index(sep) + 1 :]
                        if remaining_seps:
                            result.extend(
                                _recursive_split(part, remaining_seps, chunk_size)
                            )
                        else:
                            # Hard split as last resort
                            for j in range(0, len(part), chunk_size):
                                result.append(part[j : j + chunk_size])
                        current = ""
                    else:
                        current = part

            if current:
                result.append(current)

            return result

    # No separator found — hard split
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def chunk_documents(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    """Chunk a list of documents."""
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    logger.info(f"Total chunks from {len(docs)} documents: {len(all_chunks)}")
    return all_chunks


# ---------------------------------------------------------------------------
# Structured (section-aware) chunking
# ---------------------------------------------------------------------------

# Header patterns for common document structures
_HEADER_PATTERNS = [
    re.compile(r"^#{1,6}\s+.+$"),  # Markdown headers
    re.compile(r"^\d+\.?\d*\.?\s+[A-Z].+$"),  # Numbered sections
    re.compile(
        r"^(?:Abstract|Introduction|Methods|Results|Discussion|"
        r"Conclusion|References|Acknowledgments|Summary|Background)\s*$",
        re.IGNORECASE,
    ),
]


def _is_header(line: str) -> tuple[bool, int]:
    """Check if a line is a section header.

    Returns:
        (is_header, level) where level indicates nesting depth.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 200:
        return False, 0

    # Markdown headers: # Title, ## Subtitle, etc.
    md_match = re.match(r"^(#{1,6})\s+", stripped)
    if md_match:
        return True, len(md_match.group(1))

    # Numbered sections: 1. Introduction, 2.1 Methods
    num_match = re.match(r"^(\d+(?:\.\d+)*)\.\s+[A-Z]", stripped)
    if num_match:
        level = num_match.group(1).count(".") + 1
        return True, level

    # All-caps lines (likely headers) — min 4, max 80 chars
    if stripped.isupper() and 4 <= len(stripped) <= 80:
        return True, 1

    # Named section patterns (Abstract, Introduction, etc.)
    for pattern in _HEADER_PATTERNS[2:]:
        if pattern.match(stripped):
            return True, 1

    return False, 0


def _detect_sections(text: str) -> list[dict]:
    """Split text into sections based on header detection.

    Returns:
        List of {"title": str, "content": str, "level": int} dicts.
    """
    lines = text.split("\n")
    sections: list[dict] = []
    current_title = ""
    current_content_lines: list[str] = []
    current_level = 0

    for line in lines:
        is_hdr, level = _is_header(line)
        if is_hdr:
            # Save previous section
            if current_content_lines or current_title:
                sections.append(
                    {
                        "title": current_title.strip(),
                        "content": "\n".join(current_content_lines).strip(),
                        "level": current_level,
                    }
                )
            current_title = line.strip()
            current_content_lines = []
            current_level = level
        else:
            current_content_lines.append(line)

    # Save last section
    if current_content_lines or current_title:
        sections.append(
            {
                "title": current_title.strip(),
                "content": "\n".join(current_content_lines).strip(),
                "level": current_level,
            }
        )

    return sections


def chunk_document_structured(
    doc: Document,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Chunk]:
    """Split a document into chunks respecting section boundaries.

    Detects document structure (headers, sections) and chunks within section
    boundaries. Falls back to recursive character splitting for sections that
    exceed chunk_size.

    Enriches chunk metadata with section_title and document_title.

    Args:
        doc: The document to chunk.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.

    Returns:
        List of Chunk objects with enriched metadata.
    """
    text = doc.content.strip()
    if not text:
        return []

    sections = _detect_sections(text)

    # If no meaningful sections detected, fall back to basic chunking
    if len(sections) <= 1:
        return chunk_document(doc, chunk_size, chunk_overlap)

    chunks: list[Chunk] = []
    # Use first top-level section title as document title
    doc_title = (
        sections[0]["title"] if sections and sections[0]["level"] <= 1 else ""
    )

    for section in sections:
        section_text = section["content"]
        if not section_text.strip():
            continue

        # If section fits in one chunk, keep it whole
        if len(section_text) <= chunk_size:
            clean_text = preprocess_for_embedding(section_text.strip())
            metadata = {
                **doc.metadata,
                "chunk_index": len(chunks),
                "section_title": section["title"],
                "document_title": doc_title,
            }
            chunks.append(Chunk(text=clean_text, metadata=metadata))
        else:
            # Sub-chunk the section using existing recursive split
            sub_doc = Document(content=section_text, metadata=doc.metadata)
            sub_chunks = chunk_document(sub_doc, chunk_size, chunk_overlap)
            for sc in sub_chunks:
                sc.metadata["section_title"] = section["title"]
                sc.metadata["document_title"] = doc_title
                sc.metadata["chunk_index"] = len(chunks)
                chunks.append(sc)

    # Update total_chunks on all chunks
    for c in chunks:
        c.metadata["total_chunks"] = len(chunks)

    logger.info(
        f"Structured chunking of '{doc.metadata.get('filename', 'unknown')}': "
        f"{len(sections)} sections -> {len(chunks)} chunks"
    )
    return chunks


def chunk_documents_auto(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    structured: bool = False,
) -> list[Chunk]:
    """Chunk documents using either structured or basic chunking.

    Args:
        docs: List of documents to chunk.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
        structured: If True, use section-aware chunking.

    Returns:
        List of Chunk objects.
    """
    chunk_fn = chunk_document_structured if structured else chunk_document
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_fn(doc, chunk_size, chunk_overlap))
    logger.info(f"Total chunks from {len(docs)} documents: {len(all_chunks)}")
    return all_chunks
