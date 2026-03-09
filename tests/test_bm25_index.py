"""Tests for the BM25 index.

Note: BM25Okapi's IDF formula gives zero or negative scores when a search term
appears in all (or most) documents in a very small corpus. Tests use corpora
of 3+ documents so the IDF component produces meaningful discrimination.
"""

from src.vector.bm25_index import BM25Document, BM25Index


def _build_index_with_background(*target_texts):
    """Build a BM25 index with target texts plus background docs for IDF to work."""
    idx = BM25Index()
    ids = [f"c{i}" for i in range(len(target_texts) + 2)]
    texts = list(target_texts) + [
        "unrelated background document about cooking",
        "another filler document about gardening",
    ]
    metas = [{} for _ in texts]
    idx.add_documents(ids, texts, metas)
    return idx


class TestBM25Index:
    def test_empty_index_returns_empty(self):
        idx = BM25Index()
        results = idx.search("plasma")
        assert results == []

    def test_count_starts_at_zero(self):
        idx = BM25Index()
        assert idx.count() == 0

    def test_add_documents_increases_count(self):
        idx = BM25Index()
        idx.add_documents(
            chunk_ids=["c1", "c2"],
            texts=["plasma confinement", "magnetic field"],
            metadatas=[{"src": "a"}, {"src": "b"}],
        )
        assert idx.count() == 2

    def test_search_returns_relevant_results(self):
        idx = BM25Index()
        idx.add_documents(
            chunk_ids=["c1", "c2", "c3"],
            texts=[
                "Plasma confinement in stellarators",
                "Chocolate cake recipe with frosting",
                "Plasma stability and MHD modes",
            ],
            metadatas=[{}, {}, {}],
        )

        results = idx.search("plasma confinement")
        assert len(results) > 0
        # The plasma-related docs should rank highest
        top_doc = results[0][0]
        assert "plasma" in top_doc.text.lower()

    def test_search_respects_top_k(self):
        idx = BM25Index()
        idx.add_documents(
            chunk_ids=["c1", "c2", "c3", "c4"],
            texts=["plasma a", "plasma b", "plasma c", "other topic"],
            metadatas=[{}, {}, {}, {}],
        )

        results = idx.search("plasma", top_k=2)
        assert len(results) <= 2

    def test_search_returns_zero_score_filtered(self):
        idx = BM25Index()
        idx.add_documents(
            chunk_ids=["c1"],
            texts=["The quick brown fox"],
            metadatas=[{}],
        )

        results = idx.search("stellarator confinement")
        # No matching terms, should return empty (zero-score filtered)
        assert len(results) == 0

    def test_search_returns_document_with_correct_fields(self):
        # Need 3+ docs for BM25 IDF to produce positive scores
        idx = BM25Index()
        idx.add_documents(
            chunk_ids=["chunk_42", "chunk_43", "chunk_44"],
            texts=[
                "W7-X stellarator optimization",
                "unrelated document about cooking recipes",
                "another document about gardening tips",
            ],
            metadatas=[{"filename": "doc.pdf"}, {}, {}],
        )

        results = idx.search("stellarator")
        assert len(results) >= 1
        doc, score = results[0]
        assert isinstance(doc, BM25Document)
        assert doc.chunk_id == "chunk_42"
        assert doc.text == "W7-X stellarator optimization"
        assert doc.metadata == {"filename": "doc.pdf"}
        assert score > 0

    def test_build_from_vector_store_data(self):
        idx = BM25Index()
        idx.build_from_vector_store_data(
            ids=["a", "b", "c"],
            documents=[
                "plasma physics confinement",
                "magnetic field optimization",
                "unrelated cooking recipe",
            ],
            metadatas=[{}, {}, {}],
        )
        assert idx.count() == 3
        results = idx.search("plasma")
        assert len(results) > 0

    def test_build_replaces_existing_data(self):
        idx = BM25Index()
        idx.add_documents(["old1"], ["old text"], [{}])
        assert idx.count() == 1

        idx.build_from_vector_store_data(
            ids=["new1", "new2"],
            documents=["new text one", "new text two"],
            metadatas=[{}, {}],
        )
        assert idx.count() == 2

    def test_clear_removes_all_data(self):
        idx = BM25Index()
        idx.add_documents(["c1"], ["some text"], [{}])
        assert idx.count() == 1

        idx.clear()
        assert idx.count() == 0
        assert idx.search("text") == []

    def test_tokenizer_handles_special_characters(self):
        idx = _build_index_with_background(
            "W7-X stellarator quasi-isodynamic device"
        )
        # Hyphens are preserved in tokenizer, so W7-X should match
        results = idx.search("W7-X")
        assert len(results) > 0
        assert results[0][0].text.startswith("W7-X")

    def test_case_insensitive_search(self):
        idx = _build_index_with_background("Plasma Confinement in stellarators")

        results_lower = idx.search("plasma confinement")
        results_upper = idx.search("PLASMA CONFINEMENT")
        assert len(results_lower) > 0
        assert len(results_upper) > 0

    def test_ranks_more_relevant_doc_higher(self):
        idx = BM25Index()
        idx.add_documents(
            chunk_ids=["relevant", "partial", "irrelevant"],
            texts=[
                "plasma confinement stellarator magnetic field optimization",
                "plasma heating methods",
                "gardening tips and cooking recipes",
            ],
            metadatas=[{}, {}, {}],
        )

        results = idx.search("plasma confinement stellarator")
        assert len(results) >= 2
        # The most relevant doc should rank first
        assert results[0][0].chunk_id == "relevant"
        assert results[0][1] > results[1][1]  # Higher score
