"""Calibration & two-type abstention decision engine (Phase 6 implementation target)."""

from __future__ import annotations

from typing import List, Optional, Tuple

from nlp_engine.schemas import Candidate


class AbstentionEngine:
    """Two-type abstention decision logic (abstain-sense and abstain-substitution)."""

    def __init__(
        self,
        sense_threshold: float = 0.0,
        substitution_threshold: float = 0.0,
    ) -> None:
        self.sense_threshold = sense_threshold
        self.substitution_threshold = substitution_threshold

    def decide(
        self,
        ranked_candidates: List[Candidate],
        sense_confidence: Optional[float] = None,
    ) -> Tuple[Optional[str], bool, str]:
        """Return (recommendation, abstained, abstain_type)."""
        if sense_confidence is not None and sense_confidence < self.sense_threshold:
            return None, True, "sense"

        if not ranked_candidates:
            return None, True, "substitution"

        best = ranked_candidates[0]
        if best.scores.get("total", 0.0) < self.substitution_threshold:
            return None, True, "substitution"

        return best.display_word, False, "none"
