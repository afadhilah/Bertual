"""Word-level tokenizer preserving character spans for exact position alignment."""

from __future__ import annotations

import re
from typing import List

from nlp_engine.schemas import TokenSpan

# Keeps hyphenated Indonesian reduplications (e.g., "daun-daun", "ragu-ragu") as one token.
_TOKEN_PATTERN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*|[^\w\s]")


def tokenize_with_offsets(text: str) -> List[TokenSpan]:
    """Tokenize text into word/punctuation spans with exact character offsets."""
    return [
        TokenSpan(text=match.group(0), start=match.start(), end=match.end())
        for match in _TOKEN_PATTERN.finditer(text)
    ]


def tokenize_words(text: str) -> List[str]:
    """Return word/punctuation token strings."""
    return [span.text for span in tokenize_with_offsets(text)]
