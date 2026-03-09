"""Neo4j knowledge graph construction with entity deduplication."""

import logging

from neo4j import GraphDatabase

from src.config import settings
from src.extraction.entity_extractor import Entity, ExtractionResult, Relationship

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Builds and manages a Neo4j knowledge graph from extracted entities."""

    def __init__(
        self,
        uri: str | None = None,
        user: str | None = None,
        password: str | None = None,
    ):
        self._uri = uri or settings.neo4j_uri
        self._user = user or settings.neo4j_user
        self._password = password or settings.neo4j_password
        self._driver = None

    def connect(self):
        """Establish connection to Neo4j."""
        self._driver = GraphDatabase.driver(
            self._uri, auth=(self._user, self._password)
        )
        # Verify connectivity
        self._driver.verify_connectivity()
        logger.info(f"Connected to Neo4j at {self._uri}")
        self._create_indexes()

    def close(self):
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()
            logger.info("Neo4j connection closed")

    def _create_indexes(self):
        """Create indexes for efficient queries."""
        with self._driver.session() as session:
            # Create a unique constraint on entity name + type
            session.run(
                "CREATE INDEX entity_name IF NOT EXISTS "
                "FOR (e:Entity) ON (e.name)"
            )
            session.run(
                "CREATE INDEX entity_type IF NOT EXISTS "
                "FOR (e:Entity) ON (e.entity_type)"
            )
            # Full-text index for search
            try:
                session.run(
                    "CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS "
                    "FOR (e:Entity) ON EACH [e.name]"
                )
            except Exception:
                # Fulltext index may already exist
                pass
        logger.info("Neo4j indexes created")

    def create_entity(self, entity: Entity, source_id: str | None = None) -> None:
        """Create or merge an entity node in the graph.

        Uses MERGE to deduplicate entities with the same name and type.
        Tracks which source documents contributed to each entity for
        incremental cleanup.
        """
        with self._driver.session() as session:
            if source_id:
                session.run(
                    """
                    MERGE (e:Entity {name: $name, entity_type: $type})
                    ON CREATE SET e.created_at = datetime(),
                                  e.source_documents = [$source_id]
                    ON MATCH SET e.updated_at = datetime(),
                                 e.source_documents = CASE
                                   WHEN NOT $source_id IN coalesce(e.source_documents, [])
                                   THEN coalesce(e.source_documents, []) + $source_id
                                   ELSE e.source_documents
                                 END
                    """,
                    name=entity.name.lower().strip(),
                    type=entity.type.lower().strip(),
                    source_id=source_id,
                )
            else:
                session.run(
                    """
                    MERGE (e:Entity {name: $name, entity_type: $type})
                    ON CREATE SET e.created_at = datetime()
                    ON MATCH SET e.updated_at = datetime()
                    """,
                    name=entity.name.lower().strip(),
                    type=entity.type.lower().strip(),
                )

    def create_relationship(
        self, rel: Relationship, source_id: str | None = None
    ) -> None:
        """Create a relationship between two entities.

        Automatically creates entities if they don't exist yet.
        Tracks source document provenance on relationships.
        """
        with self._driver.session() as session:
            if source_id:
                session.run(
                    """
                    MERGE (source:Entity {name: $source_name})
                    ON CREATE SET source.source_documents = [$source_id]
                    ON MATCH SET source.source_documents = CASE
                        WHEN NOT $source_id IN coalesce(source.source_documents, [])
                        THEN coalesce(source.source_documents, []) + $source_id
                        ELSE source.source_documents END
                    MERGE (target:Entity {name: $target_name})
                    ON CREATE SET target.source_documents = [$source_id]
                    ON MATCH SET target.source_documents = CASE
                        WHEN NOT $source_id IN coalesce(target.source_documents, [])
                        THEN coalesce(target.source_documents, []) + $source_id
                        ELSE target.source_documents END
                    MERGE (source)-[r:RELATES {relation_type: $relation}]->(target)
                    ON CREATE SET r.created_at = datetime(),
                                  r.source_documents = [$source_id]
                    ON MATCH SET r.source_documents = CASE
                        WHEN NOT $source_id IN coalesce(r.source_documents, [])
                        THEN coalesce(r.source_documents, []) + $source_id
                        ELSE r.source_documents END
                    """,
                    source_name=rel.source.lower().strip(),
                    target_name=rel.target.lower().strip(),
                    relation=rel.relation.lower().strip(),
                    source_id=source_id,
                )
            else:
                session.run(
                    """
                    MERGE (source:Entity {name: $source_name})
                    MERGE (target:Entity {name: $target_name})
                    MERGE (source)-[r:RELATES {relation_type: $relation}]->(target)
                    ON CREATE SET r.created_at = datetime()
                    """,
                    source_name=rel.source.lower().strip(),
                    target_name=rel.target.lower().strip(),
                    relation=rel.relation.lower().strip(),
                )

    def build_from_extraction(
        self, result: ExtractionResult, source_id: str | None = None
    ) -> dict:
        """Insert all entities and relationships from an extraction result.

        Args:
            result: The extraction result to insert.
            source_id: Optional document source ID for provenance tracking.

        Returns:
            Summary dict with counts of created entities and relationships.
        """
        entity_count = 0
        rel_count = 0

        for entity in result.entities:
            self.create_entity(entity, source_id=source_id)
            entity_count += 1

        for rel in result.relationships:
            self.create_relationship(rel, source_id=source_id)
            rel_count += 1

        logger.info(
            f"Built graph from extraction: {entity_count} entities, {rel_count} relationships"
        )
        return {"entities_created": entity_count, "relationships_created": rel_count}

    def build_from_results(self, results: list[ExtractionResult]) -> dict:
        """Insert entities and relationships from multiple extraction results."""
        total_entities = 0
        total_rels = 0

        for result in results:
            summary = self.build_from_extraction(result)
            total_entities += summary["entities_created"]
            total_rels += summary["relationships_created"]

        return {
            "total_entities": total_entities,
            "total_relationships": total_rels,
        }

    def delete_entities_by_source(self, source_id: str) -> dict:
        """Remove entities and relationships that came exclusively from one document.

        For entities with multiple sources, just removes this source from the list.
        For entities with only this source, deletes the entity entirely.

        Args:
            source_id: The document source ID whose entities should be cleaned up.

        Returns:
            Summary dict with counts of deleted and updated entities.
        """
        with self._driver.session() as session:
            # Delete relationships that only came from this document
            result = session.run(
                """
                MATCH ()-[r:RELATES]->()
                WHERE $source_id IN coalesce(r.source_documents, [])
                  AND size(coalesce(r.source_documents, [])) = 1
                DELETE r
                RETURN count(r) AS deleted
                """,
                source_id=source_id,
            )
            rels_deleted = result.single()["deleted"]

            # Remove source from multi-source relationships
            session.run(
                """
                MATCH ()-[r:RELATES]->()
                WHERE $source_id IN coalesce(r.source_documents, [])
                  AND size(coalesce(r.source_documents, [])) > 1
                SET r.source_documents = [x IN r.source_documents WHERE x <> $source_id]
                """,
                source_id=source_id,
            )

            # Delete entities that only came from this document
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE $source_id IN coalesce(e.source_documents, [])
                  AND size(coalesce(e.source_documents, [])) = 1
                DETACH DELETE e
                RETURN count(e) AS deleted
                """,
                source_id=source_id,
            )
            entities_deleted = result.single()["deleted"]

            # Remove source from multi-source entities
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE $source_id IN coalesce(e.source_documents, [])
                  AND size(coalesce(e.source_documents, [])) > 1
                SET e.source_documents = [x IN e.source_documents WHERE x <> $source_id]
                RETURN count(e) AS updated
                """,
                source_id=source_id,
            )
            entities_updated = result.single()["updated"]

        logger.info(
            f"Cleanup for {source_id}: deleted {entities_deleted} entities, "
            f"{rels_deleted} relationships, updated {entities_updated} entities"
        )
        return {
            "entities_deleted": entities_deleted,
            "relationships_deleted": rels_deleted,
            "entities_updated": entities_updated,
        }

    def clear_graph(self) -> None:
        """Delete all nodes and relationships from the graph."""
        with self._driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.info("Graph cleared")

    def get_stats(self) -> dict:
        """Get basic graph statistics."""
        with self._driver.session() as session:
            node_count = session.run("MATCH (n) RETURN count(n) AS count").single()["count"]
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) AS count").single()["count"]
            return {"nodes": node_count, "relationships": rel_count}
