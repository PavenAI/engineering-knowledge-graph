"""Tests for the cross-encoder reranker."""

from unittest.mock import MagicMock, patch

from src.vector.reranker import Reranker
from src.vector.vector_store import SearchResult


class TestReranker:
    def _make_result(self, text, score=0.5, chunk_id=""):
        return SearchResult(chunk_text=text, metadata={}, score=score, chunk_id=chunk_id)

    @patch("src.vector.reranker.Reranker._init_model")
    def test_rerank_reorders_by_cross_encoder_score(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = MagicMock()
        # Simulate cross-encoder scores: second result is most relevant
        reranker._model.predict.return_value = [0.1, 0.9, 0.5]

        results = [
            self._make_result("low relevance", score=0.8),
            self._make_result("high relevance", score=0.3),
            self._make_result("medium relevance", score=0.5),
        ]

        reranked = reranker.rerank("test query", results, top_k=3)
        assert len(reranked) == 3
        assert reranked[0].chunk_text == "high relevance"
        assert reranked[1].chunk_text == "medium relevance"
        assert reranked[2].chunk_text == "low relevance"

    @patch("src.vector.reranker.Reranker._init_model")
    def test_rerank_respects_top_k(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = MagicMock()
        reranker._model.predict.return_value = [0.9, 0.8, 0.7, 0.1]

        results = [self._make_result(f"text {i}") for i in range(4)]

        reranked = reranker.rerank("query", results, top_k=2)
        assert len(reranked) == 2

    @patch("src.vector.reranker.Reranker._init_model")
    def test_rerank_updates_scores(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = MagicMock()
        reranker._model.predict.return_value = [0.42]

        results = [self._make_result("text", score=0.99)]
        reranked = reranker.rerank("query", results, top_k=1)

        assert abs(reranked[0].score - 0.42) < 0.001

    @patch("src.vector.reranker.Reranker._init_model")
    def test_rerank_empty_results(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = MagicMock()

        reranked = reranker.rerank("query", [], top_k=5)
        assert reranked == []

    @patch("src.vector.reranker.Reranker._init_model")
    def test_rerank_without_model_returns_truncated(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = None  # Model failed to load

        results = [self._make_result(f"text {i}") for i in range(5)]
        reranked = reranker.rerank("query", results, top_k=3)

        assert len(reranked) == 3
        # Original order preserved (no re-ranking)
        assert reranked[0].chunk_text == "text 0"

    @patch("src.vector.reranker.Reranker._init_model")
    def test_is_available_with_model(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = MagicMock()
        assert reranker.is_available is True

    @patch("src.vector.reranker.Reranker._init_model")
    def test_is_available_without_model(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = None
        assert reranker.is_available is False

    @patch("src.vector.reranker.Reranker._init_model")
    def test_rerank_passes_correct_pairs_to_model(self, mock_init):
        reranker = Reranker.__new__(Reranker)
        reranker._model = MagicMock()
        reranker._model.predict.return_value = [0.5, 0.3]

        results = [
            self._make_result("doc about plasma"),
            self._make_result("doc about magnets"),
        ]

        reranker.rerank("what is plasma?", results, top_k=2)

        # Verify the model received (query, doc) pairs
        call_args = reranker._model.predict.call_args[0][0]
        assert call_args == [
            ("what is plasma?", "doc about plasma"),
            ("what is plasma?", "doc about magnets"),
        ]
