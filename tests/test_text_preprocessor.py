"""Tests for the text preprocessor."""

from src.vector.text_preprocessor import preprocess_for_embedding, preprocess_query


class TestPreprocessForEmbedding:
    def test_empty_string_returns_empty(self):
        assert preprocess_for_embedding("") == ""

    def test_none_returns_none(self):
        assert preprocess_for_embedding(None) is None

    def test_normalizes_unicode(self):
        # NFKC normalization: ﬁ -> fi
        result = preprocess_for_embedding("conﬁnement")
        assert "fi" in result

    def test_removes_control_characters(self):
        result = preprocess_for_embedding("plasma\x00\x01\x02 confinement")
        assert "\x00" not in result
        assert "\x01" not in result
        assert "plasma" in result
        assert "confinement" in result

    def test_preserves_newlines_and_tabs(self):
        result = preprocess_for_embedding("line1\nline2\ttab")
        assert "\n" in result
        assert "\t" not in result  # tabs get collapsed to spaces

    def test_fixes_broken_hyphenation(self):
        result = preprocess_for_embedding("stellara-\ntor optimization")
        assert "stellarator" in result

    def test_fixes_hyphenation_with_extra_spaces(self):
        result = preprocess_for_embedding("confine-\n  ment time")
        assert "confinement" in result

    def test_collapses_horizontal_whitespace(self):
        result = preprocess_for_embedding("plasma    confinement")
        assert "plasma confinement" in result

    def test_limits_consecutive_newlines(self):
        result = preprocess_for_embedding("section1\n\n\n\n\nsection2")
        assert "\n\n\n" not in result
        assert "\n\n" in result

    def test_strips_leading_trailing_whitespace(self):
        result = preprocess_for_embedding("  text  ")
        assert result == "text"

    def test_normalizes_w7x_standard(self):
        result = preprocess_for_embedding("The W7-X device")
        assert "W7-X" in result

    def test_normalizes_w7x_with_spaces(self):
        result = preprocess_for_embedding("The W 7 - X device")
        assert "W7-X" in result

    def test_normalizes_w7x_no_dash(self):
        result = preprocess_for_embedding("The W7X device")
        assert "W7-X" in result

    def test_normalizes_w7x_en_dash(self):
        result = preprocess_for_embedding("The W7\u2013X device")
        assert "W7-X" in result

    def test_normalizes_w7x_case_insensitive(self):
        result = preprocess_for_embedding("the w7-x device")
        assert "W7-X" in result

    def test_real_physics_text(self):
        text = (
            "The W 7-X stellara-\ntor achieves quasi-iso-\n"
            "dynamicity through careful   optimization\x00."
        )
        result = preprocess_for_embedding(text)
        assert "W7-X" in result
        assert "stellarator" in result
        assert "\x00" not in result
        assert "  " not in result


class TestPreprocessQuery:
    def test_empty_string(self):
        assert preprocess_query("") == ""

    def test_none_returns_none(self):
        assert preprocess_query(None) is None

    def test_collapses_whitespace(self):
        result = preprocess_query("plasma   confinement   in   stellarators")
        assert "  " not in result
        assert "plasma confinement in stellarators" == result

    def test_strips_whitespace(self):
        result = preprocess_query("  query  ")
        assert result == "query"

    def test_normalizes_w7x(self):
        result = preprocess_query("What is w 7 x?")
        assert "W7-X" in result

    def test_preserves_question_marks(self):
        result = preprocess_query("What is plasma confinement?")
        assert result.endswith("?")
