"""Baseline B2: Context-free static embedding (e.g., fastText Indonesian) substitution."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

import numpy as np

from nlp_engine.ranking.scoring import cosine_similarity
from nlp_engine.schemas import Candidate


class StaticEmbeddingBaselineB2:
    """Ranks substitutes by static vector cosine similarity (no contextual awareness)."""

    def __init__(self, vectors: Dict[str, np.ndarray]) -> None:
        self.vectors = {k.lower(): np.asarray(v, dtype=np.float32) for k, v in vectors.items()}

    @classmethod
    def from_vec_file(
        cls,
        path: Path | str,
        vocab_filter: Optional[Set[str]] = None,
        max_words: int = 50000,
    ) -> "StaticEmbeddingBaselineB2":
        """Stream fastText/Word2Vec .vec file, optionally restricted to vocab_filter."""
        vectors: Dict[str, np.ndarray] = {}
        target_vocab = {w.lower() for w in vocab_filter} if vocab_filter else None

        with Path(path).open("r", encoding="utf-8", errors="ignore") as handle:
            header = handle.readline()
            parts = header.strip().split()
            if len(parts) != 2 or not parts[0].isdigit():
                handle.seek(0)

            for idx, line in enumerate(handle):
                if idx >= max_words and target_vocab is None:
                    break
                tokens = line.rstrip().split(" ")
                if len(tokens) < 10:
                    continue
                word = tokens[0].lower()
                if target_vocab is not None and word not in target_vocab:
                    continue
                vectors[word] = np.asarray(tokens[1:], dtype=np.float32)
                if target_vocab is not None and len(vectors) >= len(target_vocab):
                    break

        return cls(vectors)

    def predict(
        self,
        target_word: str,
        candidate_pool: Optional[Iterable[str]] = None,
        top_k: int = 5,
    ) -> List[Candidate]:
        """Rank candidate_pool (or full loaded vocab) by cosine similarity to target_word."""
        t_key = target_word.lower()
        if t_key not in self.vectors:
            return []

        t_vec = self.vectors[t_key]
        pool = (
            [w.lower() for w in candidate_pool]
            if candidate_pool is not None
            else list(self.vectors.keys())
        )

        scored: List[Candidate] = []
        seen = set()
        for word in pool:
            if word == t_key or word in seen or word not in self.vectors:
                continue
            seen.add(word)
            sim = cosine_similarity(t_vec, self.vectors[word])
            scored.append(
                Candidate(
                    word=word,
                    source="static_embedding",
                    raw_score=sim,
                    scores={"S_static": round(sim, 4), "total": round(sim, 4)},
                )
            )

        scored.sort(key=lambda c: c.raw_score, reverse=True)
        return scored[:top_k]
