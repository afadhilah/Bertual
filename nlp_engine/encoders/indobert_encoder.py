"""IndoBERT contextual encoder with layer pooling, PLL scoring, and MLM verification."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

# Ensure Hugging Face Transformers uses PyTorch only and never imports global TensorFlow
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import torch
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from nlp_engine.preprocessing.alignment import align_target_to_subtokens
from nlp_engine.schemas import AlignedInput

DEFAULT_INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
FALLBACK_MLM_MODEL = "indolem/indobert-base-uncased"


def _select_device(device: Optional[str] = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def check_mlm_head(model_name: str, device: Optional[str] = None) -> Dict[str, object]:
    """Verify whether a Hugging Face checkpoint contains trained MLM head weights."""
    dev = _select_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model, loading_info = AutoModelForMaskedLM.from_pretrained(
        model_name, output_loading_info=True
    )
    model.to(dev)
    model.eval()

    missing_keys: List[str] = loading_info.get("missing_keys", [])
    mlm_missing = [k for k in missing_keys if "cls.predictions" in k or "lm_head" in k]
    has_trained_mlm_head = len(mlm_missing) == 0

    mask_token = tokenizer.mask_token or "[MASK]"
    probe_sentences = [
        f"Saya {mask_token} menyelesaikan pekerjaan ini.",
        f"Ular kobra itu memiliki {mask_token} yang mematikan.",
    ]
    probe_predictions: Dict[str, List[Tuple[str, float]]] = {}

    with torch.no_grad():
        for sent in probe_sentences:
            inputs = tokenizer(sent, return_tensors="pt").to(dev)
            mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(
                as_tuple=True
            )[0]
            if len(mask_positions) == 0:
                probe_predictions[sent] = []
                continue
            mask_idx = int(mask_positions[0].item())
            logits = model(**inputs).logits[0, mask_idx]
            probs = torch.softmax(logits, dim=-1)
            top_probs, top_ids = torch.topk(probs, k=5)
            preds = [
                (tokenizer.convert_ids_to_tokens(int(tid)), round(float(p), 4))
                for tid, p in zip(top_ids.tolist(), top_probs.tolist())
            ]
            probe_predictions[sent] = preds

    return {
        "model_name": model_name,
        "device": dev,
        "vocab_size": tokenizer.vocab_size,
        "is_fast_tokenizer": bool(getattr(tokenizer, "is_fast", False)),
        "has_trained_mlm_head": has_trained_mlm_head,
        "missing_mlm_keys": mlm_missing,
        "probe_predictions": probe_predictions,
    }


class IndoBERTEncoder:
    """Wrapper around IndoBERT for contextual target embeddings and MLM/PLL scoring."""

    def __init__(
        self,
        model_name: str = DEFAULT_INDOBERT_MODEL,
        device: Optional[str] = None,
        load_mlm: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = _select_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.has_trained_mlm_head = False

        if load_mlm:
            model, loading_info = AutoModelForMaskedLM.from_pretrained(
                model_name, output_loading_info=True
            )
            missing = loading_info.get("missing_keys", [])
            self.has_trained_mlm_head = not any(
                "cls.predictions" in k or "lm_head" in k for k in missing
            )
            self.mlm_model = model.to(self.device).eval()
            self.encoder = self.mlm_model.base_model
        else:
            self.mlm_model = None
            self.encoder = AutoModel.from_pretrained(model_name).to(self.device).eval()

    def align(
        self, sentence: str, target_index: int, expected_target_word: Optional[str] = None
    ) -> AlignedInput:
        return align_target_to_subtokens(
            sentence=sentence,
            target_index=target_index,
            tokenizer=self.tokenizer,
            expected_target_word=expected_target_word,
        )

    def encode_target(
        self,
        aligned: AlignedInput,
        layer_strategy: str = "last",
    ) -> np.ndarray:
        """Extract contextual vector h_target = mean(H[subtoken_span]).

        Args:
            aligned: AlignedInput produced by `align_target_to_subtokens`.
            layer_strategy: "last" (final layer) or "last4_avg" (mean of last 4 layers).
        """
        encoded = self.tokenizer(
            aligned.normalized_sentence,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.encoder(**encoded, output_hidden_states=True)
            if layer_strategy == "last":
                hidden = outputs.last_hidden_state[0]
            elif layer_strategy == "last4_avg":
                hidden = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0)[0]
            else:
                raise ValueError(f"Unsupported layer_strategy: {layer_strategy}")

        start, end = aligned.subtoken_span
        span_vecs = hidden[start:end]
        if span_vecs.numel() == 0:
            raise ValueError(f"Empty subtoken span {aligned.subtoken_span} for '{aligned.target_word}'.")
        return span_vecs.mean(dim=0).detach().cpu().numpy()

    def score_masked_substitution(
        self,
        tokens: List[str],
        target_index: int,
        candidate_word: str,
    ) -> float:
        """Estimate contextual naturalness log-probability for candidate_word at target_index."""
        if self.mlm_model is None:
            raise RuntimeError("MLM head is not loaded. Initialize IndoBERTEncoder(load_mlm=True).")

        mask_tok = self.tokenizer.mask_token or "[MASK]"
        masked_tokens = list(tokens)
        masked_tokens[target_index] = mask_tok
        masked_sentence = " ".join(masked_tokens)

        inputs = self.tokenizer(masked_sentence, return_tensors="pt", truncation=True).to(
            self.device
        )
        mask_positions = (inputs["input_ids"][0] == self.tokenizer.mask_token_id).nonzero(
            as_tuple=True
        )[0]
        if len(mask_positions) == 0:
            return -100.0

        mask_pos = int(mask_positions[0].item())
        cand_ids = self.tokenizer.encode(candidate_word, add_special_tokens=False)
        if not cand_ids:
            return -100.0

        with torch.no_grad():
            logits = self.mlm_model(**inputs).logits[0, mask_pos]
            log_probs = torch.log_softmax(logits, dim=-1)
            # Average log-prob across candidate subtokens (first subtoken when single-token)
            score = float(log_probs[cand_ids].mean().item())
        return score
