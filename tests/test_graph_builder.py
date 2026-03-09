"""Tests for the Neo4j graph builder (with mocked driver)."""

import pytest
from unittest.mock import MagicMock, patch

from src.extraction.entity_extractor import Entity, ExtractionResult, Relationship
from src.graph.graph_builder import GraphBuilder


class TestGraphBuilder:
    def setup_method(self):
        """Create a GraphBuilder with a mocked Neo4j driver."""
        self.builder = GraphBuilder(uri="bolt://fake:7687", user="neo4j", password="test")
        self.mock_driver = MagicMock()
        self.mock_session = MagicMock()
        self.mock_driver.session.return_value.__enter__ = MagicMock(return_value=self.mock_session)
        self.mock_driver.session.return_value.__exit__ = MagicMock(return_value=False)
        self.builder._driver = self.mock_driver

    def test_create_entity_uses_merge(self):
        entity = Entity(type="concept", name="Plasma Confinement")
        self.builder.create_entity(entity)
        self.mock_session.run.assert_called_once()
        cypher = self.mock_session.run.call_args[0][0]
        assert "MERGE" in cypher

    def test_create_entity_lowercases_name(self):
        entity = Entity(type="device", name="Stellarator")
        self.builder.create_entity(entity)
        kwargs = self.mock_session.run.call_args[1]
        assert kwargs["name"] == "stellarator"

    def test_create_relationship_uses_merge(self):
        rel = Relationship(source="stellarator", relation="uses", target="plasma confinement")
        self.builder.create_relationship(rel)
        cypher = self.mock_session.run.call_args[0][0]
        assert "MERGE" in cypher

    def test_build_from_extraction_returns_counts(self, sample_extraction_result):
        result = self.builder.build_from_extraction(sample_extraction_result)
        assert result["entities_created"] == 3
        assert result["relationships_created"] == 2

    def test_build_from_results_aggregates(self):
        r1 = ExtractionResult(
            entities=[Entity(type="concept", name="a")],
            relationships=[Relationship(source="a", relation="uses", target="b")],
        )
        r2 = ExtractionResult(
            entities=[Entity(type="device", name="b")],
            relationships=[],
        )
        result = self.builder.build_from_results([r1, r2])
        assert result["total_entities"] == 2
        assert result["total_relationships"] == 1

    def test_get_stats(self):
        mock_result = MagicMock()
        mock_result.single.return_value = {"count": 42}
        self.mock_session.run.return_value = mock_result
        stats = self.builder.get_stats()
        assert isinstance(stats, dict)
        assert stats["nodes"] == 42
