"""Dictionary / lexicon-based candidate generator with source tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from nlp_engine.schemas import Candidate


class LexicalDictionary:
    """Loads synonym candidates from a structured JSON lexicon (and optional sense filter)."""

    def __init__(self, entries: Dict[str, Dict[str, List[str]]]) -> None:
        # Normalized structure: {word_lower: {sense_id_or_all: [syn1, syn2, ...]}}
        self._entries: Dict[str, Dict[str, List[str]]] = {
            k.lower(): v for k, v in entries.items()
        }

    @classmethod
    def from_json(cls, path: Path | str) -> "LexicalDictionary":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = data.get("lexicon", data)
        return cls(entries)

    def get_candidates(
        self,
        target_word: str,
        sense_id: Optional[str] = None,
    ) -> List[Candidate]:
        """Return synonym candidates; if sense_id is None, returns union across all senses."""
        word_entry = self._entries.get(target_word.lower(), {})
        if not word_entry:
            return []

        raw_words: List[str] = []
        if sense_id is not None:
            # Strict sense filtering: NEVER leak synonyms from other senses when sense_id is specified
            raw_words = list(word_entry.get(sense_id, []))
        else:
            seen = set()
            for syn_list in word_entry.values():
                for w in syn_list:
                    wl = w.lower()
                    if wl not in seen and wl != target_word.lower():
                        seen.add(wl)
                        raw_words.append(w)

        return [
            Candidate(word=w, source="dictionary", raw_score=1.0)
            for w in raw_words
            if w.lower() != target_word.lower()
        ]
