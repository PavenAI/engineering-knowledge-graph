"""Document loading pipeline for PDF and text files."""

import logging
import os
from dataclasses import dataclass, field

from PyPDF2 import PdfReader

from io import BytesIO

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a loaded document with its content and metadata."""

    content: str
    metadata: dict = field(default_factory=dict)


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text content from a PDF file.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Extracted text as a single string.
    """
    reader = PdfReader(file_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def load_text_file(file_path: str) -> str:
    """Load text content from a plain text file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_documents(data_dir: str) -> list[Document]:
    """Walk a directory and load all PDF and text files as Documents.

    Args:
        data_dir: Path to the directory containing documents.

    Returns:
        List of Document objects with content and metadata.
    """
    documents = []

    for root, _, files in os.walk(data_dir):
        for filename in sorted(files):
            file_path = os.path.join(root, filename)
            ext = os.path.splitext(filename)[1].lower()

            try:
                if ext == ".pdf":
                    content = extract_text_from_pdf(file_path)
                    reader = PdfReader(file_path)
                    metadata = {
                        "source": file_path,
                        "filename": filename,
                        "type": "pdf",
                        "pages": len(reader.pages),
                    }
                elif ext in (".txt", ".md"):
                    content = load_text_file(file_path)
                    metadata = {
                        "source": file_path,
                        "filename": filename,
                        "type": "text",
                    }
                else:
                    continue

                if content.strip():
                    documents.append(Document(content=content, metadata=metadata))
                    logger.info(f"Loaded: {filename} ({len(content)} chars)")
                else:
                    logger.warning(f"Skipped empty file: {filename}")

            except Exception as e:
                logger.error(f"Failed to load {filename}: {e}")

    logger.info(f"Loaded {len(documents)} documents from {data_dir}")
    return documents


def load_document_from_bytes(
    content: bytes, filename: str, metadata: dict | None = None
) -> Document:
    """Load a document from raw bytes (for files fetched from Drive API or Slack).

    Args:
        content: Raw file content as bytes.
        filename: Original filename (used to determine file type).
        metadata: Additional metadata to attach to the document.

    Returns:
        A Document object with extracted text content.
    """
    ext = os.path.splitext(filename)[1].lower()
    doc_metadata = metadata or {}
    doc_metadata["filename"] = filename

    if ext == ".pdf":
        reader = PdfReader(BytesIO(content))
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
        text_content = "\n\n".join(pages)
        doc_metadata["type"] = "pdf"
        doc_metadata["pages"] = len(reader.pages)
    elif ext in (".txt", ".md"):
        text_content = content.decode("utf-8", errors="replace")
        doc_metadata["type"] = "text"
    elif ext in (".docx",):
        # Google Docs exported as plain text arrive as .txt,
        # but handle .docx as raw text fallback
        text_content = content.decode("utf-8", errors="replace")
        doc_metadata["type"] = "text"
    else:
        # Default: treat as plain text
        text_content = content.decode("utf-8", errors="replace")
        doc_metadata["type"] = "text"

    if not text_content.strip():
        logger.warning(f"Empty content from bytes for: {filename}")

    logger.info(f"Loaded from bytes: {filename} ({len(text_content)} chars)")
    return Document(content=text_content, metadata=doc_metadata)
