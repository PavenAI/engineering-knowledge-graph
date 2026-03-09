"""ChromaDB vector store for semantic search over document chunks."""

import logging

import chromadb

from src.config import settings
from src.ingestion.text_chunker import Chunk
from src.vector.bm25_index import BM25Index
from src.vector.embeddings import EmbeddingService
from src.vector.text_preprocessor import preprocess_query

logger = logging.getLogger(__name__)


class SearchResult:
    """Represents a single search result from the vector store."""

    def __init__(
        self, chunk_text: str, metadata: dict, score: float, chunk_id: str = ""
    ):
        self.chunk_text = chunk_text
        self.metadata = metadata
        self.score = score
        self.chunk_id = chunk_id

    def to_dict(self) -> dict:
        return {
            "text": self.chunk_text,
            "metadata": self.metadata,
            "score": self.score,
        }


class VectorStore:
    """Manages document chunk embeddings in ChromaDB for semantic search."""

    COLLECTION_NAME = "document_chunks"

    def __init__(self, embedding_service: EmbeddingService | None = None):
        self._embedding_service = embedding_service or EmbeddingService()
        self._client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        # Initialize BM25 index for hybrid search
        self._bm25_index = BM25Index()
        if settings.enable_hybrid_search:
            self._sync_bm25_from_chromadb()

        logger.info(
            f"ChromaDB initialized at {settings.chroma_persist_dir} "
            f"(collection: {self.COLLECTION_NAME}, "
            f"existing docs: {self._collection.count()})"
        )

    def _sync_bm25_from_chromadb(self) -> None:
        """Sync the BM25 index with existing ChromaDB data at startup."""
        count = self._collection.count()
        if count == 0:
            return

        try:
            data = self._collection.get(include=["documents", "metadatas"])
            if data["ids"] and data["documents"]:
                self._bm25_index.build_from_vector_store_data(
                    ids=data["ids"],
                    documents=data["documents"],
                    metadatas=data["metadatas"] or [{} for _ in data["ids"]],
                )
        except Exception as e:
            logger.warning(f"BM25 sync from ChromaDB failed: {e}")

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and store document chunks in the vector database.

        Args:
            chunks: List of text chunks to embed and store.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]

        # Generate embeddings
        embeddings = self._embedding_service.embed_batch(texts)

        # Upsert into ChromaDB
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        # Update BM25 index
        if settings.enable_hybrid_search:
            self._bm25_index.add_documents(ids, texts, metadatas)

        logger.info(f"Added {len(chunks)} chunks to vector store")
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Perform semantic search for the most relevant document chunks.

        Args:
            query: The search query text.
            top_k: Number of results to return.

        Returns:
            List of SearchResult objects sorted by relevance.
        """
        if self._collection.count() == 0:
            logger.warning("Vector store is empty — no results to return")
            return []

        query = preprocess_query(query)
        query_embedding = self._embedding_service.embed_text(query)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results["documents"] and results["documents"][0]:
            ids = results.get("ids", [[]])[0]
            for i, (doc, meta, distance) in enumerate(
                zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )
            ):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                # Convert to similarity score (1 = identical, 0 = orthogonal)
                score = 1 - (distance / 2)
                chunk_id = ids[i] if i < len(ids) else ""
                search_results.append(
                    SearchResult(
                        chunk_text=doc, metadata=meta, score=score, chunk_id=chunk_id
                    )
                )

        return search_results

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        semantic_weight: float | None = None,
        bm25_weight: float | None = None,
    ) -> list[SearchResult]:
        """Hybrid search combining semantic similarity and BM25 keyword matching.

        Uses Reciprocal Rank Fusion (RRF) to combine ranked lists from both
        retrieval methods.

        Args:
            query: The search query text.
            top_k: Number of results to return.
            semantic_weight: Weight for semantic results (default from config).
            bm25_weight: Weight for BM25 results (default from config).

        Returns:
            List of SearchResult objects sorted by fused relevance.
        """
        if semantic_weight is None:
            semantic_weight = settings.semantic_weight
        if bm25_weight is None:
            bm25_weight = settings.bm25_weight

        fetch_k = top_k * 3  # Over-fetch for fusion

        # Semantic results
        semantic_results = self.search(query, top_k=fetch_k)

        # BM25 results
        query_preprocessed = preprocess_query(query)
        bm25_results = self._bm25_index.search(query_preprocessed, top_k=fetch_k)

        # Reciprocal Rank Fusion
        rrf_k = 60  # RRF constant
        rrf_scores: dict[str, float] = {}
        result_map: dict[str, SearchResult] = {}

        for rank, sr in enumerate(semantic_results):
            key = sr.chunk_id or sr.chunk_text[:50]
            rrf_scores[key] = rrf_scores.get(key, 0) + semantic_weight / (
                rrf_k + rank + 1
            )
            result_map[key] = sr

        for rank, (doc, _score) in enumerate(bm25_results):
            key = doc.chunk_id
            rrf_scores[key] = rrf_scores.get(key, 0) + bm25_weight / (
                rrf_k + rank + 1
            )
            if key not in result_map:
                result_map[key] = SearchResult(
                    chunk_text=doc.text,
                    metadata=doc.metadata,
                    score=0.0,
                    chunk_id=doc.chunk_id,
                )

        # Sort by fused score
        sorted_keys = sorted(
            rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True
        )

        fused = []
        for key in sorted_keys[:top_k]:
            sr = result_map[key]
            sr.score = rrf_scores[key]
            fused.append(sr)

        return fused

    def delete_by_ids(self, ids: list[str]) -> int:
        """Delete chunks by their IDs (for re-ingestion of updated documents).

        Args:
            ids: List of chunk IDs to delete.

        Returns:
            Number of IDs requested for deletion.
        """
        if not ids:
            return 0
        self._collection.delete(ids=ids)

        # Rebuild BM25 index after deletion
        if settings.enable_hybrid_search:
            self._sync_bm25_from_chromadb()

        logger.info(f"Deleted {len(ids)} chunks from vector store")
        return len(ids)

    def count(self) -> int:
        """Return the number of chunks in the store."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete all data from the vector store."""
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._bm25_index.clear()
        logger.info("Vector store cleared")
