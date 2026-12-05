"""Contextual ranker computing S_ctx, S_sem, and optional S_wsd."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nlp_engine.ranking.scoring import combine_scores, cosine_similarity, min_max_normalize
from nlp_engine.schemas import AlignedInput, Candidate


class ContextualRanker:
    """Ranks substitution candidates in context for Path A (gamma=0) and Path B (gamma>0)."""

    def __init__(
        self,
        encoder: Any,
        alpha: float = 0.5,
        beta: float = 0.5,
        gamma: float = 0.0,
        layer_strategy: str = "last",
    ) -> None:
        self.encoder = encoder
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.layer_strategy = layer_strategy

    def rank(
        self,
        aligned: AlignedInput,
        candidates: List[Candidate],
        wsd_scores: Optional[Dict[str, float]] = None,
    ) -> List[Candidate]:
        """Score and sort candidates descending by total contextual score."""
        if not candidates:
            return []

        h_orig = self.encoder.encode_target(aligned, layer_strategy=self.layer_strategy)
        orig_ll = (
            self.encoder.score_masked_substitution(
                aligned.tokens, aligned.target_index, aligned.target_word
            )
            if getattr(self.encoder, "mlm_model", None) is not None
            else 0.0
        )

        raw_ctx: List[float] = []
        raw_sem: List[float] = []

        for cand in candidates:
            sub_word = cand.display_word
            # S_ctx: relative masked log-probability change vs original word
            if getattr(self.encoder, "mlm_model", None) is not None:
                cand_ll = self.encoder.score_masked_substitution(
                    aligned.tokens, aligned.target_index, sub_word
                )
                raw_ctx.append(cand_ll - orig_ll)
            else:
                raw_ctx.append(cand.raw_score)

            # S_sem: contextual cosine similarity between h_target and h_cand
            sub_tokens = list(aligned.tokens)
            sub_tokens[aligned.target_index] = sub_word
            sub_sentence = " ".join(sub_tokens)
            sub_aligned = self.encoder.align(
                sub_sentence, aligned.target_index, expected_target_word=sub_word
            )
            h_cand = self.encoder.encode_target(
                sub_aligned, layer_strategy=self.layer_strategy
            )
            raw_sem.append(cosine_similarity(h_orig, h_cand))

        norm_ctx = min_max_normalize(raw_ctx)

        for cand, s_ctx, s_sem in zip(candidates, norm_ctx, raw_sem):
            s_wsd = 0.0
            if wsd_scores is not None:
                s_wsd = float(wsd_scores.get(cand.word.lower(), 0.0))
            cand.scores = combine_scores(
                s_ctx=s_ctx,
                s_sem=s_sem,
                s_wsd=s_wsd,
                alpha=self.alpha,
                beta=self.beta,
                gamma=self.gamma,
            )

        return sorted(
            candidates, key=lambda c: c.scores.get("total", -1e9), reverse=True
        )
