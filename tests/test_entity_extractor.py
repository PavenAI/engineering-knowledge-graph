"""Tests for the entity extraction module (local/mock mode)."""

import pytest

from src.extraction.entity_extractor import (
    Entity,
    EntityExtractor,
    ExtractionResult,
    Relationship,
    merge_extraction_results,
    normalize_entity_name,
)
from src.ingestion.text_chunker import Chunk


class TestEntityExtractorMockMode:
    """Test the keyword-based mock extractor (no Vertex AI needed)."""

    def setup_method(self):
        """Force local/mock mode regardless of .env settings."""
        import src.config
        self._original = src.config.settings.use_vertex_ai
        src.config.settings.use_vertex_ai = False
        self.extractor = EntityExtractor()

    def teardown_method(self):
        import src.config
        src.config.settings.use_vertex_ai = self._original

    def test_extracts_known_entities(self):
        chunk = Chunk(
            text="Plasma confinement in the stellarator depends on magnetic field strength.",
            chunk_id="test_001",
        )
        result = self.extractor.extract(chunk)
        names = {e.name for e in result.entities}
        assert "plasma confinement" in names
        assert "stellarator" in names
        assert "magnetic field strength" in names

    def test_extracts_relationships_between_found_entities(self):
        chunk = Chunk(
            text="The stellarator uses magnetic confinement for plasma confinement experiments.",
            chunk_id="test_002",
        )
        result = self.extractor.extract(chunk)
        rel_pairs = [(r.source, r.target) for r in result.relationships]
        assert ("stellarator", "magnetic confinement") in rel_pairs

    def test_returns_extraction_result_for_non_domain_text(self):
        chunk = Chunk(text="The weather today is sunny and warm.", chunk_id="test_003")
        result = self.extractor.extract(chunk)
        assert isinstance(result, ExtractionResult)

    def test_w7x_entities_extracted(self):
        chunk = Chunk(
            text="Wendelstein 7-X uses an island divertor for power exhaust control.",
            chunk_id="test_004",
        )
        result = self.extractor.extract(chunk)
        names = {e.name for e in result.entities}
        assert "wendelstein 7-x" in names
        assert "island divertor" in names

    def test_extract_batch(self):
        chunks = [
            Chunk(text="Plasma confinement is key to fusion energy.", chunk_id="b1"),
            Chunk(text="Stellarator uses magnetic confinement.", chunk_id="b2"),
        ]
        results = self.extractor.extract_batch(chunks)
        assert len(results) == 2
        assert all(isinstance(r, ExtractionResult) for r in results)

    def test_source_chunk_id_preserved(self):
        chunk = Chunk(text="Plasma confinement research.", chunk_id="my_id_123")
        result = self.extractor.extract(chunk)
        assert result.source_chunk_id == "my_id_123"


class TestMergeExtractionResults:
    def test_deduplicates_entities_by_lowercase_name(self):
        r1 = ExtractionResult(
            entities=[Entity(type="concept", name="Plasma Confinement")],
            relationships=[],
        )
        r2 = ExtractionResult(
            entities=[Entity(type="concept", name="plasma confinement")],
            relationships=[],
        )
        merged = merge_extraction_results([r1, r2])
        assert len(merged.entities) == 1

    def test_preserves_all_relationships(self):
        r1 = ExtractionResult(
            entities=[],
            relationships=[Relationship(source="a", relation="tests", target="b")],
        )
        r2 = ExtractionResult(
            entities=[],
            relationships=[Relationship(source="c", relation="uses", target="d")],
        )
        merged = merge_extraction_results([r1, r2])
        assert len(merged.relationships) == 2

    def test_empty_list_returns_empty_result(self):
        merged = merge_extraction_results([])
        assert len(merged.entities) == 0
        assert len(merged.relationships) == 0

    def test_different_types_same_name_not_deduplicated(self):
        r1 = ExtractionResult(
            entities=[Entity(type="concept", name="plasma")],
            relationships=[],
        )
        r2 = ExtractionResult(
            entities=[Entity(type="experiment", name="plasma")],
            relationships=[],
        )
        merged = merge_extraction_results([r1, r2])
        assert len(merged.entities) == 2


class TestNewEntityTypes:
    """Test extraction of Proxima-relevant entity types."""

    def setup_method(self):
        import src.config
        self._original = src.config.settings.use_vertex_ai
        src.config.settings.use_vertex_ai = False
        self.extractor = EntityExtractor()

    def teardown_method(self):
        import src.config
        src.config.settings.use_vertex_ai = self._original

    def test_extracts_optimization_approach(self):
        chunk = Chunk(
            text="The quasi-isodynamic optimization minimizes neoclassical transport.",
            chunk_id="new_001",
        )
        result = self.extractor.extract(chunk)
        types = {e.type for e in result.entities}
        names = {e.name for e in result.entities}
        assert "optimization_approach" in types
        assert "quasi-isodynamic" in names

    def test_extracts_computational_tool(self):
        chunk = Chunk(
            text="VMEC computes the three-dimensional equilibrium. DKES evaluates transport.",
            chunk_id="new_002",
        )
        result = self.extractor.extract(chunk)
        names = {e.name for e in result.entities}
        assert "vmec" in names
        assert "dkes" in names

    def test_extracts_material(self):
        chunk = Chunk(
            text="REBCO tapes enable high-temperature superconductor magnets.",
            chunk_id="new_003",
        )
        result = self.extractor.extract(chunk)
        names = {e.name for e in result.entities}
        assert "rebco" in names

    def test_extracts_design_metric(self):
        chunk = Chunk(
            text="The effective ripple was reduced below 1% through optimization.",
            chunk_id="new_004",
        )
        result = self.extractor.extract(chunk)
        names = {e.name for e in result.entities}
        assert "effective ripple" in names

    def test_proxima_relevant_relationships(self):
        chunk = Chunk(
            text="VMEC computes plasma equilibrium. The quasi-isodynamic approach "
            "optimizes neoclassical transport in the stellarator.",
            chunk_id="new_005",
        )
        result = self.extractor.extract(chunk)
        rel_tuples = [(r.source, r.relation, r.target) for r in result.relationships]
        assert ("vmec", "computes", "plasma equilibrium") in rel_tuples


class TestEntityNormalization:
    """Test entity alias normalization."""

    def test_w7x_normalizes(self):
        assert normalize_entity_name("W7-X") == "wendelstein 7-x"
        assert normalize_entity_name("w7x") == "wendelstein 7-x"
        assert normalize_entity_name("w 7-x") == "wendelstein 7-x"

    def test_qi_normalizes(self):
        assert normalize_entity_name("QI") == "quasi-isodynamic"
        assert normalize_entity_name("qi") == "quasi-isodynamic"

    def test_hts_normalizes(self):
        assert normalize_entity_name("HTS") == "high-temperature superconductor"

    def test_unknown_name_passes_through(self):
        assert normalize_entity_name("plasma confinement") == "plasma confinement"

    def test_normalization_applied_in_mock_extraction(self):
        """Verify that mock extraction applies normalization."""
        import src.config
        original = src.config.settings.use_vertex_ai
        src.config.settings.use_vertex_ai = False
        try:
            extractor = EntityExtractor()
            chunk = Chunk(
                text="W7-X is a stellarator device.",
                chunk_id="norm_001",
            )
            result = extractor.extract(chunk)
            names = {e.name for e in result.entities}
            # Should be normalized to "wendelstein 7-x", not "w7-x"
            assert "wendelstein 7-x" in names
        finally:
            src.config.settings.use_vertex_ai = original


class TestConfidenceFiltering:
    """Test confidence-based filtering of extraction results."""

    def test_filter_removes_low_confidence(self):
        result = ExtractionResult(
            entities=[
                Entity(type="concept", name="plasma", confidence=0.9),
                Entity(type="concept", name="noise", confidence=0.2),
            ],
            relationships=[
                Relationship(source="a", relation="tests", target="b", confidence=0.8),
                Relationship(source="c", relation="uses", target="d", confidence=0.1),
            ],
        )
        filtered = result.filter_by_confidence(0.5)
        assert len(filtered.entities) == 1
        assert filtered.entities[0].name == "plasma"
        assert len(filtered.relationships) == 1
        assert filtered.relationships[0].source == "a"

    def test_default_confidence_is_1(self):
        entity = Entity(type="concept", name="test")
        assert entity.confidence == 1.0

        rel = Relationship(source="a", relation="tests", target="b")
        assert rel.confidence == 1.0

    def test_filter_preserves_chunk_id(self):
        result = ExtractionResult(
            entities=[Entity(type="concept", name="x", confidence=0.9)],
            source_chunk_id="my_chunk",
        )
        filtered = result.filter_by_confidence(0.5)
        assert filtered.source_chunk_id == "my_chunk"
