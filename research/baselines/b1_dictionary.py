"""Baseline B1: Context-free dictionary / IndoWordNet lexical substitution."""

from __future__ import annotations

from pathlib import Path
from typing import List

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.schemas import Candidate


class DictionaryBaselineB1:
    """Returns dictionary synonyms without considering sentence context."""

    def __init__(self, dictionary: LexicalDictionary) -> None:
        self.dictionary = dictionary

    @classmethod
    def from_json(cls, lexicon_path: Path | str) -> "DictionaryBaselineB1":
        return cls(LexicalDictionary.from_json(lexicon_path))

    def predict(self, target_word: str, top_k: int = 5) -> List[Candidate]:
        cands = self.dictionary.get_candidates(target_word, sense_id=None)
        for rank, cand in enumerate(cands):
            cand.scores = {"total": round(1.0 / (rank + 1), 4)}
        return cands[:top_k]
