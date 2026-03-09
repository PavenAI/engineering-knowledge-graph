"""BM25 keyword index for hybrid search."""

import logging
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


@dataclass
class BM25Document:
    """A document in the BM25 index."""

    chunk_id: str
    text: str
    metadata: dict


class BM25Index:
    """In-memory BM25 index over document chunks."""

    def __init__(self):
        self._documents: list[BM25Document] = []
        self._bm25: BM25Okapi | None = None
        self._tokenized_corpus: list[list[str]] = []

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercasing tokenizer."""
        text = text.lower()
        text = re.sub(r"[^\w\s\-]", " ", text)
        return text.split()

    def add_documents(
        self, chunk_ids: list[str], texts: list[str], metadatas: list[dict]
    ) -> int:
        """Add documents to the BM25 index and rebuild."""
        for cid, text, meta in zip(chunk_ids, texts, metadatas):
            self._documents.append(
                BM25Document(chunk_id=cid, text=text, metadata=meta)
            )
            self._tokenized_corpus.append(self._tokenize(text))

        # Rebuild BM25 (it is not incremental)
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)

        return len(chunk_ids)

    def search(self, query: str, top_k: int = 10) -> list[tuple[BM25Document, float]]:
        """Search the BM25 index.

        Returns:
            List of (document, score) tuples sorted by relevance.
        """
        if not self._bm25 or not self._documents:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        indexed_scores = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]

        return [
            (self._documents[idx], float(score))
            for idx, score in indexed_scores
            if score > 0.0
        ]

    def build_from_vector_store_data(
        self, ids: list[str], documents: list[str], metadatas: list[dict]
    ) -> None:
        """Rebuild the full index from existing ChromaDB data (for startup sync)."""
        self._documents = []
        self._tokenized_corpus = []
        self.add_documents(ids, documents, metadatas)
        logger.info(f"BM25 index built with {len(self._documents)} documents")

    def count(self) -> int:
        """Return the number of documents in the index."""
        return len(self._documents)

    def clear(self) -> None:
        """Clear all data from the index."""
        self._documents = []
        self._tokenized_corpus = []
        self._bm25 = None
