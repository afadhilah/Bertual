"""Baseline B3: Pure contextual lexical substitution (Path A without WSD)."""

from __future__ import annotations

from typing import Any, Optional

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.candidates.mlm_generator import MLMGenerator
from nlp_engine.pipeline import BertualPipeline
from nlp_engine.ranking.contextual_ranker import ContextualRanker
from nlp_engine.schemas import PipelineOutput


class ContextualLSBaselineB3:
    """Path A baseline: IndoBERT MLM (+ optional dictionary) + contextual ranking (no WSD)."""

    def __init__(
        self,
        encoder: Any,
        dictionary: Optional[LexicalDictionary] = None,
        alpha: float = 0.5,
        beta: float = 0.5,
    ) -> None:
        mlm_gen = (
            MLMGenerator(encoder)
            if getattr(encoder, "mlm_model", None) is not None
            else None
        )
        ranker = ContextualRanker(encoder=encoder, alpha=alpha, beta=beta, gamma=0.0)
        self.pipeline = BertualPipeline(
            encoder=encoder,
            dictionary=dictionary,
            mlm_generator=mlm_gen,
            ranker=ranker,
        )

    def predict(
        self, sentence: str, target_index: int, top_k_mlm: int = 15
    ) -> PipelineOutput:
        return self.pipeline.run(
            sentence=sentence,
            target_index=target_index,
            mode="path_a",
            top_k_mlm=top_k_mlm,
        )
