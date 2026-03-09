"""Tests for the improved query engine."""

from unittest.mock import MagicMock, patch

from src.pipeline.query_engine import QueryEngine, FUSION_SYNONYMS
from src.vector.vector_store import SearchResult


def _make_result(text, score=0.8, chunk_id=""):
    return SearchResult(
        chunk_text=text, metadata={"filename": "test.txt"}, score=score, chunk_id=chunk_id
    )


class TestScoreThresholding:
    @patch("src.pipeline.query_engine.settings")
    def test_filters_below_vector_threshold(self, mock_settings):
        mock_settings.use_vertex_ai = False
        mock_settings.enable_reranking = False
        mock_settings.enable_hybrid_search = False
        mock_settings.enable_query_expansion = False
        mock_settings.min_vector_score = 0.5
        mock_settings.min_relevance_score = 0.3

        engine = QueryEngine.__new__(QueryEngine)
        engine._reranker = None

        results = [
            _make_result("good", score=0.9),
            _make_result("ok", score=0.6),
            _make_result("bad", score=0.2),
        ]

        filtered = engine._filter_by_score(results)
        assert len(filtered) == 2
        assert all(r.score >= 0.5 for r in filtered)

    @patch("src.pipeline.query_engine.settings")
    def test_keeps_at_least_one_result(self, mock_settings):
        mock_settings.use_vertex_ai = False
        mock_settings.enable_reranking = False
        mock_settings.min_vector_score = 0.99
        mock_settings.min_relevance_score = 0.99

        engine = QueryEngine.__new__(QueryEngine)
        engine._reranker = None

        results = [_make_result("only one", score=0.1)]
        filtered = engine._filter_by_score(results)
        assert len(filtered) == 1

    @patch("src.pipeline.query_engine.settings")
    def test_empty_results_returns_empty(self, mock_settings):
        mock_settings.use_vertex_ai = False
        mock_settings.enable_reranking = False
        mock_settings.min_vector_score = 0.5

        engine = QueryEngine.__new__(QueryEngine)
        engine._reranker = None

        filtered = engine._filter_by_score([])
        assert filtered == []

    @patch("src.pipeline.query_engine.settings")
    def test_uses_relevance_threshold_when_reranker_active(self, mock_settings):
        mock_settings.min_relevance_score = 0.0
        mock_settings.min_vector_score = 0.99

        engine = QueryEngine.__new__(QueryEngine)
        mock_reranker = MagicMock()
        mock_reranker.is_available = True
        engine._reranker = mock_reranker

        results = [_make_result("text", score=0.5)]
        filtered = engine._filter_by_score(results)
        # Should use min_relevance_score (0.0) not min_vector_score (0.99)
        assert len(filtered) == 1


class TestQueryExpansionLocal:
    def test_expands_stellarator(self):
        engine = QueryEngine.__new__(QueryEngine)

        expansions = engine._expand_query_local("What is a stellarator?")
        assert len(expansions) > 0
        assert any("helical device" in e for e in expansions)

    def test_expands_w7x(self):
        engine = QueryEngine.__new__(QueryEngine)

        expansions = engine._expand_query_local("How does w7-x work?")
        assert len(expansions) > 0
        assert any("wendelstein" in e for e in expansions)

    def test_no_match_returns_empty(self):
        engine = QueryEngine.__new__(QueryEngine)

        expansions = engine._expand_query_local("What is quantum computing?")
        assert expansions == []

    def test_limits_to_3_expansions(self):
        engine = QueryEngine.__new__(QueryEngine)

        # Even if multiple synonyms match, limit to 3
        expansions = engine._expand_query_local(
            "plasma confinement in w7-x stellarator"
        )
        assert len(expansions) <= 3


class TestEntityExtractionKeyword:
    @patch("src.pipeline.query_engine.settings")
    def test_extracts_domain_terms(self, mock_settings):
        mock_settings.use_vertex_ai = False

        engine = QueryEngine.__new__(QueryEngine)
        engine._llm = None

        entities = engine._extract_entities_keyword(
            "What is plasma confinement in a tokamak?"
        )
        assert "plasma confinement" in entities
        assert "tokamak" in entities

    @patch("src.pipeline.query_engine.settings")
    def test_extracts_significant_words(self, mock_settings):
        mock_settings.use_vertex_ai = False

        engine = QueryEngine.__new__(QueryEngine)
        engine._llm = None

        entities = engine._extract_entities_keyword(
            "Describe the optimization process"
        )
        assert any("optimization" in e for e in entities)

    @patch("src.pipeline.query_engine.settings")
    def test_limits_to_10_entities(self, mock_settings):
        mock_settings.use_vertex_ai = False

        engine = QueryEngine.__new__(QueryEngine)
        engine._llm = None

        entities = engine._extract_entities_keyword(
            "plasma confinement magnetic confinement stellarator tokamak "
            "w7-x iter magnetic field plasma stability fusion energy "
            "energy transport plasma equilibrium neoclassical transport "
            "turbulence bootstrap current extra1 extra2 extra3"
        )
        assert len(entities) <= 10


class TestGraphContextFormatting:
    def test_deduplicates_by_name(self):
        engine = QueryEngine.__new__(QueryEngine)

        context = [
            {"name": "stellarator", "type": "device", "score": 0.9, "neighbors": []},
            {"name": "stellarator", "type": "device", "score": 0.8, "neighbors": []},
            {"name": "tokamak", "type": "device", "score": 0.7, "neighbors": []},
        ]

        formatted = engine._format_graph_context(context)
        # "stellarator" should appear only once
        assert formatted.count("stellarator") == 1
        assert "tokamak" in formatted

    def test_sorts_by_score(self):
        engine = QueryEngine.__new__(QueryEngine)

        context = [
            {"name": "low_score", "type": "concept", "score": 0.1, "neighbors": []},
            {"name": "high_score", "type": "concept", "score": 0.9, "neighbors": []},
        ]

        formatted = engine._format_graph_context(context)
        # high_score should appear before low_score
        assert formatted.index("high_score") < formatted.index("low_score")

    def test_empty_context_returns_message(self):
        engine = QueryEngine.__new__(QueryEngine)
        formatted = engine._format_graph_context([])
        assert "No graph context" in formatted

    def test_limits_neighbors_per_entity(self):
        engine = QueryEngine.__new__(QueryEngine)

        neighbors = [
            {"name": f"neighbor_{i}", "relation": "related_to"}
            for i in range(20)
        ]
        context = [
            {"name": "entity", "type": "concept", "score": 1.0, "neighbors": neighbors},
        ]

        formatted = engine._format_graph_context(context)
        # Should limit to 5 neighbors
        neighbor_count = formatted.count("neighbor_")
        assert neighbor_count <= 5


class TestProximaDomainExpansion:
    """Test Proxima-relevant synonym expansions."""

    def test_expands_qi(self):
        engine = QueryEngine.__new__(QueryEngine)
        expansions = engine._expand_query_local("What is qi optimization?")
        assert len(expansions) > 0
        assert any("quasi-isodynamic" in e for e in expansions)

    def test_expands_rebco(self):
        engine = QueryEngine.__new__(QueryEngine)
        expansions = engine._expand_query_local("How does rebco work?")
        assert len(expansions) > 0

    def test_expands_permanent_magnet(self):
        engine = QueryEngine.__new__(QueryEngine)
        expansions = engine._expand_query_local("How do permanent magnet stellarators work?")
        assert len(expansions) > 0
        assert any("pm stellarator" in e or "permanent magnets" in e for e in expansions)

    def test_expands_vmec(self):
        engine = QueryEngine.__new__(QueryEngine)
        expansions = engine._expand_query_local("What does vmec compute?")
        assert len(expansions) > 0

    @patch("src.pipeline.query_engine.settings")
    def test_extracts_proxima_domain_terms(self, mock_settings):
        mock_settings.use_vertex_ai = False
        engine = QueryEngine.__new__(QueryEngine)
        engine._llm = None

        entities = engine._extract_entities_keyword(
            "How does quasi-isodynamic optimization reduce effective ripple using vmec?"
        )
        assert "quasi-isodynamic" in entities
        assert "effective ripple" in entities
        assert "vmec" in entities


class TestQueryEngineIntegration:
    @patch("src.pipeline.query_engine.settings")
    def test_query_with_mocked_vector_store(self, mock_settings):
        mock_settings.use_vertex_ai = False
        mock_settings.enable_reranking = False
        mock_settings.enable_hybrid_search = False
        mock_settings.enable_query_expansion = False
        mock_settings.min_vector_score = 0.0
        mock_settings.min_relevance_score = 0.0
        mock_settings.retrieval_top_k = 20

        mock_store = MagicMock()
        mock_store.search.return_value = [
            _make_result("Plasma is confined by magnetic fields.", score=0.85, chunk_id="c1"),
        ]

        engine = QueryEngine.__new__(QueryEngine)
        engine._vector_store = mock_store
        engine._graph = None
        engine._llm = None
        engine._reranker = None

        response = engine.query("What is plasma?", top_k=5)

        assert response.answer is not None
        assert len(response.sources) == 1
        assert "Plasma" in response.sources[0]["text"]
        assert response.graph_context == []
