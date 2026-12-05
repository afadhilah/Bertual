"""Mathematical scoring helpers for contextual lexical substitution."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D numpy vectors."""
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def min_max_normalize(values: List[float]) -> List[float]:
    """Normalize a list of floats into [0, 1]; returns 0.5 for constant lists."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-12:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def combine_scores(
    s_ctx: float,
    s_sem: float,
    s_wsd: float = 0.0,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.0,
) -> Dict[str, float]:
    """Compute weighted linear score S(c) = alpha*S_ctx + beta*S_sem + gamma*S_wsd."""
    total = alpha * s_ctx + beta * s_sem + gamma * s_wsd
    return {
        "S_ctx": round(float(s_ctx), 4),
        "S_sem": round(float(s_sem), 4),
        "S_wsd": round(float(s_wsd), 4),
        "total": round(float(total), 4),
    }
