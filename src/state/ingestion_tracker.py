"""Tracks document ingestion state in Neo4j for incremental processing."""

import json
import logging
from datetime import datetime

from neo4j import GraphDatabase

from src.config import settings
from src.state.models import DocumentRecord, IngestionStatus

logger = logging.getLogger(__name__)


class IngestionTracker:
    """Tracks which documents have been ingested, their versions, and chunk mappings.

    Uses Neo4j :Document nodes alongside the existing :Entity graph.
    """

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
        """Establish connection and create constraints."""
        self._driver = GraphDatabase.driver(
            self._uri, auth=(self._user, self._password)
        )
        self._driver.verify_connectivity()
        self._ensure_constraints()
        logger.info("IngestionTracker connected to Neo4j")

    def close(self):
        """Close the Neo4j connection."""
        if self._driver:
            self._driver.close()

    def _ensure_constraints(self):
        """Create indexes and constraints for Document nodes."""
        with self._driver.session() as session:
            session.run(
                "CREATE CONSTRAINT document_source_id IF NOT EXISTS "
                "FOR (d:Document) REQUIRE d.source_id IS UNIQUE"
            )
            session.run(
                "CREATE INDEX document_status IF NOT EXISTS "
                "FOR (d:Document) ON (d.status)"
            )
        logger.info("Document tracking constraints created")

    def get_document(self, source_id: str) -> DocumentRecord | None:
        """Retrieve a document's ingestion record by source ID."""
        with self._driver.session() as session:
            result = session.run(
                "MATCH (d:Document {source_id: $source_id}) RETURN d",
                source_id=source_id,
            )
            record = result.single()
            if not record:
                return None
            node = record["d"]
            return DocumentRecord(
                source_id=node["source_id"],
                source_type=node.get("source_type", "upload"),
                filename=node.get("filename", ""),
                content_hash=node.get("content_hash", ""),
                status=IngestionStatus(node.get("status", "completed")),
                chunk_ids=json.loads(node.get("chunk_ids", "[]")),
                entity_count=node.get("entity_count", 0),
                relationship_count=node.get("relationship_count", 0),
                ingested_at=node.get("ingested_at"),
                updated_at=node.get("updated_at"),
                error_message=node.get("error_message"),
                metadata=json.loads(node.get("metadata", "{}")),
            )

    def is_already_ingested(self, source_id: str, content_hash: str) -> bool:
        """Check if this exact version of a document has already been ingested."""
        doc = self.get_document(source_id)
        if not doc:
            return False
        return (
            doc.content_hash == content_hash
            and doc.status == IngestionStatus.COMPLETED
        )

    def mark_processing(
        self, source_id: str, filename: str, source_type: str
    ) -> None:
        """Record that ingestion has started for a document."""
        with self._driver.session() as session:
            session.run(
                """
                MERGE (d:Document {source_id: $source_id})
                SET d.filename = $filename,
                    d.source_type = $source_type,
                    d.status = $status,
                    d.updated_at = datetime()
                ON CREATE SET d.ingested_at = datetime()
                """,
                source_id=source_id,
                filename=filename,
                source_type=source_type,
                status=IngestionStatus.PROCESSING.value,
            )

    def mark_completed(
        self,
        source_id: str,
        content_hash: str,
        chunk_ids: list[str],
        entity_count: int,
        relationship_count: int = 0,
    ) -> None:
        """Record successful ingestion with chunk and entity counts."""
        with self._driver.session() as session:
            session.run(
                """
                MATCH (d:Document {source_id: $source_id})
                SET d.status = $status,
                    d.content_hash = $content_hash,
                    d.chunk_ids = $chunk_ids,
                    d.entity_count = $entity_count,
                    d.relationship_count = $relationship_count,
                    d.updated_at = datetime(),
                    d.error_message = null
                """,
                source_id=source_id,
                status=IngestionStatus.COMPLETED.value,
                content_hash=content_hash,
                chunk_ids=json.dumps(chunk_ids),
                entity_count=entity_count,
                relationship_count=relationship_count,
            )

    def mark_failed(self, source_id: str, error: str) -> None:
        """Record a failed ingestion attempt."""
        with self._driver.session() as session:
            session.run(
                """
                MATCH (d:Document {source_id: $source_id})
                SET d.status = $status,
                    d.error_message = $error,
                    d.updated_at = datetime()
                """,
                source_id=source_id,
                status=IngestionStatus.FAILED.value,
                error=error,
            )

    def get_chunk_ids_for_document(self, source_id: str) -> list[str]:
        """Get all chunk IDs that belong to a document (for cleanup on re-ingestion)."""
        doc = self.get_document(source_id)
        if not doc:
            return []
        return doc.chunk_ids

    def get_recent_activity(self, limit: int = 20) -> list[DocumentRecord]:
        """Return recently ingested documents for the status dashboard."""
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (d:Document)
                RETURN d
                ORDER BY d.updated_at DESC
                LIMIT $limit
                """,
                limit=limit,
            )
            records = []
            for row in result:
                node = row["d"]
                records.append(
                    DocumentRecord(
                        source_id=node["source_id"],
                        source_type=node.get("source_type", "upload"),
                        filename=node.get("filename", ""),
                        content_hash=node.get("content_hash", ""),
                        status=IngestionStatus(node.get("status", "completed")),
                        chunk_ids=json.loads(node.get("chunk_ids", "[]")),
                        entity_count=node.get("entity_count", 0),
                        relationship_count=node.get("relationship_count", 0),
                        ingested_at=node.get("ingested_at"),
                        updated_at=node.get("updated_at"),
                        error_message=node.get("error_message"),
                        metadata=json.loads(node.get("metadata", "{}")),
                    )
                )
            return records

    def get_watcher_state(self, watcher_name: str) -> dict:
        """Load persisted watcher state (e.g., Drive page token)."""
        with self._driver.session() as session:
            result = session.run(
                "MATCH (w:WatcherState {name: $name}) RETURN w.state AS state",
                name=watcher_name,
            )
            record = result.single()
            if not record or not record["state"]:
                return {}
            return json.loads(record["state"])

    def save_watcher_state(self, watcher_name: str, state: dict) -> None:
        """Persist watcher state (e.g., Drive page token for resumption)."""
        with self._driver.session() as session:
            session.run(
                """
                MERGE (w:WatcherState {name: $name})
                SET w.state = $state, w.updated_at = datetime()
                """,
                name=watcher_name,
                state=json.dumps(state),
            )
