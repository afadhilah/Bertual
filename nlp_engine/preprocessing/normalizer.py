"""Meaning-preserving text normalization for Indonesian sentences."""

from __future__ import annotations

import re
import unicodedata

_QUOTE_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def normalize_text(text: str) -> str:
    """Normalize whitespace, unicode quotes/dashes without altering lexical meaning."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.translate(_QUOTE_MAP)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned
