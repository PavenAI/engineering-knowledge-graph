"""Cross-encoder re-ranking for search results."""

import logging

logger = logging.getLogger(__name__)


class Reranker:
    """Re-ranks search results using a cross-encoder model."""

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str | None = None):
        self._model = None
        self._model_name = model_name or self.DEFAULT_MODEL
        self._init_model()

    def _init_model(self):
        """Initialize the cross-encoder model."""
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
            logger.info(f"Reranker initialized: {self._model_name}")
        except Exception as e:
            logger.warning(f"Reranker init failed: {e}. Re-ranking disabled.")
            self._model = None

    @property
    def is_available(self) -> bool:
        """Whether the re-ranker model is loaded and ready."""
        return self._model is not None

    def rerank(self, query: str, results: list, top_k: int = 5) -> list:
        """Re-rank SearchResult objects using cross-encoder scores.

        Args:
            query: The original query.
            results: List of SearchResult objects from initial retrieval.
            top_k: Number of results to return after re-ranking.

        Returns:
            Re-ranked list of SearchResult objects with updated scores.
        """
        if not self._model or not results:
            return results[:top_k]

        # Build query-document pairs for the cross-encoder
        pairs = [(query, r.chunk_text) for r in results]

        # Score with cross-encoder
        ce_scores = self._model.predict(pairs)

        # Attach scores and sort
        scored = list(zip(results, ce_scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        reranked = []
        for result, ce_score in scored[:top_k]:
            result.score = float(ce_score)
            reranked.append(result)

        return reranked
