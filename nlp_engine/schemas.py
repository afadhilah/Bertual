"""Shared data schemas for BERTual NLP pipelines (Path A and Path B)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class TokenSpan:
    """Word-level token with character offsets in the normalized sentence."""

    text: str
    start: int
    end: int


@dataclass
class AlignedInput:
    """Preprocessed sentence with position-based target-to-subtoken alignment."""

    sentence: str
    normalized_sentence: str
    tokens: List[str]
    target_index: int
    target_word: str
    subtoken_span: Tuple[int, int]  # (start_idx, end_idx_exclusive) in encoder input_ids
    subtokens: List[str] = field(default_factory=list)


@dataclass
class Candidate:
    """Lexical substitution candidate with source tracking and component scores."""

    word: str
    source: str  # "dictionary" | "mlm" | "both" | "static_embedding"
    raw_score: float = 0.0
    inflected_word: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)  # S_ctx, S_sem, S_wsd, total
    rejected_reason: Optional[str] = None

    @property
    def display_word(self) -> str:
        return self.inflected_word or self.word


@dataclass
class PipelineOutput:
    """Unified output contract for Path A (LS only) and Path B (LS + WSD)."""

    mode: str  # "path_a" | "path_b"
    sentence: str
    target_word: str
    target_index: int
    predicted_sense: Optional[str] = None
    sense_confidence: Optional[float] = None
    upos: Optional[str] = None
    candidates: List[Candidate] = field(default_factory=list)
    recommendation: Optional[str] = None
    abstained: bool = False
    abstain_type: str = "none"  # "none" | "sense" | "substitution"
    metadata: Dict[str, object] = field(default_factory=dict)
