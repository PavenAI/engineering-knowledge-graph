"""Text preprocessing for embeddings and search."""

import re
import unicodedata


def preprocess_for_embedding(text: str) -> str:
    """Clean and normalize text before generating embeddings.

    Steps:
    1. Unicode normalization (NFKC)
    2. Remove control characters
    3. Fix broken hyphenation from PDF extraction
    4. Normalize whitespace
    5. Normalize common fusion physics notation
    """
    if not text:
        return text

    # Unicode normalize (e.g., ligatures, compatibility chars)
    text = unicodedata.normalize("NFKC", text)

    # Remove control characters (keep \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Fix broken hyphenation from PDF extraction
    # e.g., "stellara-\ntor" -> "stellarator"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)  # collapse horizontal whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)  # max 2 consecutive newlines
    text = text.strip()

    # Normalize W7-X notation variants
    text = re.sub(
        r"W\s*7\s*[-\u2010\u2011\u2012\u2013]?\s*X",
        "W7-X",
        text,
        flags=re.IGNORECASE,
    )

    return text


def preprocess_query(query: str) -> str:
    """Lighter preprocessing for search queries.

    Keeps the query close to the user's intent while normalizing basics.
    """
    if not query:
        return query

    query = unicodedata.normalize("NFKC", query)
    query = re.sub(r"\s+", " ", query).strip()
    query = re.sub(
        r"W\s*7\s*[-\u2010\u2011\u2012\u2013]?\s*X",
        "W7-X",
        query,
        flags=re.IGNORECASE,
    )

    return query
