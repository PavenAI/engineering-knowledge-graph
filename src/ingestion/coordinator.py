"""Ingestion coordinator — orchestrates the full pipeline for a single document event."""

import logging

from src.config import settings
from src.extraction.entity_extractor import EntityExtractor, merge_extraction_results
from src.graph.graph_builder import GraphBuilder
from src.ingestion.pdf_loader import Document, load_document_from_bytes
from src.ingestion.text_chunker import chunk_document, chunk_document_structured
from src.state.ingestion_tracker import IngestionTracker
from src.state.models import IngestionEvent
from src.vector.vector_store import VectorStore

logger = logging.getLogger(__name__)


class IngestionCoordinator:
    """Orchestrates document ingestion through the full pipeline.

    Wraps the existing load → chunk → extract → graph + vector flow with
    state tracking for incremental updates and deduplication.
    """

    def __init__(
        self,
        tracker: IngestionTracker,
        entity_extractor: EntityExtractor,
        graph_builder: GraphBuilder | None = None,
        vector_store: VectorStore | None = None,
    ):
        self._tracker = tracker
        self._extractor = entity_extractor
        self._graph_builder = graph_builder
        self._vector_store = vector_store

    def ingest_event(self, event: IngestionEvent) -> dict:
        """Process a single ingestion event through the full pipeline.

        Args:
            event: The ingestion event describing the document to process.

        Returns:
            Summary dict with ingestion results.
        """
        source_id = event.source_id

        # 1. Check for duplicates
        if self._tracker.is_already_ingested(source_id, event.content_hash):
            logger.info(f"Skipping already-ingested document: {source_id}")
            return {"status": "skipped", "reason": "already_ingested"}

        # 2. If this is an update, clean up old data first
        if event.is_update:
            self._cleanup_old_version(source_id)

        # 3. Mark as processing
        self._tracker.mark_processing(
            source_id, event.filename, event.source_type.value
        )

        try:
            # 4. Load document from bytes
            doc = load_document_from_bytes(
                event.content,
                event.filename,
                metadata={
                    "source_id": source_id,
                    "source_type": event.source_type.value,
                    **event.metadata,
                },
            )

            # 5. Chunk
            chunk_fn = chunk_document_structured if settings.use_structured_chunking else chunk_document
            chunks = chunk_fn(
                doc,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

            # 6. Extract entities and relationships
            results = self._extractor.extract_batch(chunks)
            merged = merge_extraction_results(results)

            # 7. Build graph (with provenance tracking)
            graph_stats = {}
            if self._graph_builder:
                try:
                    graph_stats = self._graph_builder.build_from_extraction(
                        merged, source_id=source_id
                    )
                except Exception as e:
                    logger.error(f"Graph build failed for {source_id}: {e}")
                    graph_stats = {"error": str(e)}

            # 8. Store vectors
            if self._vector_store:
                try:
                    self._vector_store.add_chunks(chunks)
                except Exception as e:
                    logger.error(f"Vector store failed for {source_id}: {e}")

            # 9. Mark completed
            chunk_ids = [c.chunk_id for c in chunks]
            self._tracker.mark_completed(
                source_id=source_id,
                content_hash=event.content_hash,
                chunk_ids=chunk_ids,
                entity_count=len(merged.entities),
                relationship_count=len(merged.relationships),
            )

            summary = {
                "status": "completed",
                "source_id": source_id,
                "chunks_created": len(chunks),
                "entities_extracted": len(merged.entities),
                "relationships_extracted": len(merged.relationships),
                "graph_stats": graph_stats,
            }
            logger.info(f"Ingestion completed for {event.filename}: {summary}")
            return summary

        except Exception as e:
            self._tracker.mark_failed(source_id, str(e))
            logger.error(f"Ingestion failed for {source_id}: {e}")
            raise

    def ingest_document(self, doc: Document, source_id: str | None = None) -> dict:
        """Ingest a pre-loaded Document directly (for backward compatibility with batch mode).

        Args:
            doc: A Document object already loaded with content.
            source_id: Optional source identifier for tracking.

        Returns:
            Summary dict with ingestion results.
        """
        # Chunk
        chunks = chunk_document(
            doc,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

        # Extract
        results = self._extractor.extract_batch(chunks)
        merged = merge_extraction_results(results)

        # Graph
        graph_stats = {}
        if self._graph_builder:
            try:
                graph_stats = self._graph_builder.build_from_extraction(
                    merged, source_id=source_id
                )
            except Exception as e:
                logger.error(f"Graph build failed: {e}")
                graph_stats = {"error": str(e)}

        # Vectors
        if self._vector_store:
            try:
                self._vector_store.add_chunks(chunks)
            except Exception as e:
                logger.error(f"Vector store failed: {e}")

        # Track if source_id provided
        if source_id and self._tracker:
            chunk_ids = [c.chunk_id for c in chunks]
            content_hash = str(hash(doc.content))
            self._tracker.mark_processing(
                source_id,
                doc.metadata.get("filename", "unknown"),
                doc.metadata.get("source_type", "upload"),
            )
            self._tracker.mark_completed(
                source_id=source_id,
                content_hash=content_hash,
                chunk_ids=chunk_ids,
                entity_count=len(merged.entities),
                relationship_count=len(merged.relationships),
            )

        return {
            "chunks_created": len(chunks),
            "entities_extracted": len(merged.entities),
            "relationships_extracted": len(merged.relationships),
            "graph_stats": graph_stats,
        }

    def _cleanup_old_version(self, source_id: str) -> None:
        """Remove old chunks and entities before re-ingesting an updated document."""
        old_chunk_ids = self._tracker.get_chunk_ids_for_document(source_id)

        # Remove from vector store
        if self._vector_store and old_chunk_ids:
            self._vector_store.delete_by_ids(old_chunk_ids)
            logger.info(
                f"Cleaned up {len(old_chunk_ids)} old chunks for {source_id}"
            )

        # Remove entities from graph that came exclusively from this document
        if self._graph_builder:
            cleanup_stats = self._graph_builder.delete_entities_by_source(source_id)
            logger.info(f"Graph cleanup for {source_id}: {cleanup_stats}")
