"""Gloss-based WSD interface (Phase 5 implementation target)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from nlp_engine.schemas import AlignedInput


@dataclass
class WSDPrediction:
    sense_id: Optional[str]
    confidence: float
    sense_scores: Dict[str, float]


class GlossWSDClassifier:
    """Placeholder interface for Phase 5 BEM-style gloss bi-encoder WSD."""

    def predict(self, aligned: AlignedInput) -> WSDPrediction:
        raise NotImplementedError(
            "GlossWSDClassifier will be trained and implemented in Phase 5."
        )
