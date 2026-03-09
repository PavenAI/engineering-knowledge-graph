"""Shared test fixtures for the Engineering Knowledge Graph test suite."""

import pytest
from unittest.mock import MagicMock

from src.ingestion.pdf_loader import Document
from src.ingestion.text_chunker import Chunk
from src.extraction.entity_extractor import Entity, Relationship, ExtractionResult


@pytest.fixture
def sample_document():
    """A sample Document with fusion physics content."""
    return Document(
        content=(
            "Plasma confinement in stellarators depends on magnetic field strength. "
            "The Wendelstein 7-X device uses magnetic confinement for fusion energy research. "
            "Neoclassical transport in quasi-isodynamic configurations is reduced compared "
            "to classical stellarators. The bootstrap current is minimized through careful "
            "optimization of the magnetic field geometry."
        ),
        metadata={"filename": "test_doc.txt", "source": "/tmp/test_doc.txt", "type": "text"},
    )


@pytest.fixture
def sample_chunks(sample_document):
    """Pre-built chunks from the sample document."""
    return [
        Chunk(
            text=sample_document.content[:120],
            metadata={**sample_document.metadata, "chunk_index": 0, "total_chunks": 2},
            chunk_id="chunk_001",
        ),
        Chunk(
            text=sample_document.content[100:],
            metadata={**sample_document.metadata, "chunk_index": 1, "total_chunks": 2},
            chunk_id="chunk_002",
        ),
    ]


@pytest.fixture
def sample_extraction_result():
    """A sample extraction result with fusion physics entities."""
    return ExtractionResult(
        entities=[
            Entity(type="concept", name="plasma confinement"),
            Entity(type="device", name="stellarator"),
            Entity(type="device", name="wendelstein 7-x"),
        ],
        relationships=[
            Relationship(source="stellarator", relation="uses", target="plasma confinement"),
            Relationship(source="wendelstein 7-x", relation="related_to", target="stellarator"),
        ],
        source_chunk_id="chunk_001",
    )


@pytest.fixture
def mock_neo4j_driver():
    """Mocked Neo4j driver and session."""
    driver = MagicMock()
    session = MagicMock()
    driver.session.return_value.__enter__ = MagicMock(return_value=session)
    driver.session.return_value.__exit__ = MagicMock(return_value=False)
    return driver, session


@pytest.fixture
def mock_embedding_service():
    """Mocked EmbeddingService returning fixed-size vectors."""
    service = MagicMock()
    service.embed_text.return_value = [0.1] * 384
    service.embed_batch.return_value = [[0.1] * 384, [0.2] * 384]
    service.dimension = 384
    return service
