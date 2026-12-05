"""Masked Language Model (MLM) candidate generator for Indonesian lexical substitution."""

from __future__ import annotations

import re
from typing import Any, List

import torch

from nlp_engine.schemas import AlignedInput, Candidate

_VALID_WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ]+)*$")


class MLMGenerator:
    """Generates top-K contextual candidates by masking the target word in IndoBERT MLM."""

    def __init__(self, encoder: Any) -> None:
        self.encoder = encoder

    def generate(
        self,
        aligned: AlignedInput,
        top_k: int = 15,
        search_k: int = 50,
    ) -> List[Candidate]:
        """Mask target_index and return up to top_k clean single-word candidates.

        Note: MLM candidates are statistically plausible fillers, NOT guaranteed synonyms.
        """
        if getattr(self.encoder, "mlm_model", None) is None:
            raise RuntimeError(
                "MLMGenerator requires an encoder initialized with load_mlm=True."
            )

        tokenizer = self.encoder.tokenizer
        mask_tok = tokenizer.mask_token or "[MASK]"
        masked_tokens = list(aligned.tokens)
        masked_tokens[aligned.target_index] = mask_tok
        masked_sentence = " ".join(masked_tokens)

        inputs = tokenizer(masked_sentence, return_tensors="pt", truncation=True).to(
            self.encoder.device
        )
        mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(
            as_tuple=True
        )[0]
        if len(mask_positions) == 0:
            return []

        mask_pos = int(mask_positions[0].item())
        with torch.no_grad():
            logits = self.encoder.mlm_model(**inputs).logits[0, mask_pos]
            probs = torch.softmax(logits, dim=-1)
            k_fetch = min(search_k, int(logits.shape[-1]))
            top_probs, top_ids = torch.topk(probs, k=k_fetch)

        target_lower = aligned.target_word.lower()
        candidates: List[Candidate] = []
        seen = set()

        for tid, prob in zip(top_ids.tolist(), top_probs.tolist()):
            token = tokenizer.convert_ids_to_tokens(int(tid))
            if not token or token.startswith("##") or token.startswith("["):
                continue
            cleaned = token.strip()
            if not _VALID_WORD_RE.match(cleaned):
                continue
            low = cleaned.lower()
            if low == target_lower or low in seen or len(low) < 2:
                continue
            seen.add(low)
            candidates.append(
                Candidate(word=cleaned, source="mlm", raw_score=float(prob))
            )
            if len(candidates) >= top_k:
                break

        return candidates
