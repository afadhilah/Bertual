"""Gloss-based WSD bi-encoder classifier (BEM-style projection over IndoBERT embeddings).

Matches contextual target representation `h_target` against gloss representations `g_k`
through shared projection heads (`W_ctx`, `W_gloss`), allowing zero-shot generalization
to unseen target words that have gloss definitions in `senses.jsonl`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlp_engine.schemas import AlignedInput


@dataclass
class WSDPrediction:
    sense_id: Optional[str]
    confidence: float
    sense_scores: Dict[str, float]
    logits: Dict[str, float]


class GlossBiEncoderHead(nn.Module):
    """Lightweight shared bi-encoder projection head over frozen IndoBERT vectors."""

    def __init__(self, input_dim: int = 768, proj_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.ctx_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.gloss_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        # Learnable logit scale (initialized near 10.0 for cosine similarity)
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def score(self, h_ctx: torch.Tensor, g_senses: torch.Tensor) -> torch.Tensor:
        """Compute similarity logits between h_ctx (..., D) and g_senses (..., K, D)."""
        z_ctx = F.normalize(self.ctx_proj(h_ctx), dim=-1)
        z_gloss = F.normalize(self.gloss_proj(g_senses), dim=-1)
        scale = torch.clamp(self.logit_scale, min=1.0, max=30.0)
        return scale * torch.sum(z_ctx.unsqueeze(-2) * z_gloss, dim=-1)


def load_senses_inventory(senses_path: Path | str) -> Dict[str, List[dict]]:
    """Load {target_lower: [sense_dicts]} from senses.jsonl."""
    inv: Dict[str, List[dict]] = {}
    for line in Path(senses_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        inv[rec["target"].lower()] = rec["senses"]
    return inv


def build_gloss_text(target: str, sense_dict: dict) -> str:
    """Construct rich gloss string for IndoBERT encoding."""
    label = sense_dict.get("label", "").replace("_", " ")
    gloss = sense_dict.get("gloss", "")
    return f"{target} ({label}): {gloss}"


def encode_gloss_inventory(
    encoder,
    senses_inventory: Dict[str, List[dict]],
    layer_strategy: str = "last4_avg",
) -> Dict[str, np.ndarray]:
    """Encode every sense_id gloss into a 768-d vector using mean pooling."""
    gloss_vecs: Dict[str, np.ndarray] = {}
    for target, senses in senses_inventory.items():
        for s in senses:
            text = build_gloss_text(target, s)
            enc = encoder.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            ).to(encoder.device)
            with torch.no_grad():
                out = encoder.encoder(**enc, output_hidden_states=True)
                if layer_strategy == "last":
                    hidden = out.last_hidden_state[0]
                else:
                    hidden = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)[0]
                # Mean pool excluding [CLS] and [SEP] when length > 2
                if hidden.shape[0] > 2:
                    vec = hidden[1:-1].mean(dim=0)
                else:
                    vec = hidden.mean(dim=0)
            gloss_vecs[s["sense_id"]] = vec.cpu().numpy()
    return gloss_vecs


class GlossWSDClassifier:
    """Trainable & serializable gloss-based WSD classifier with calibrated temperature."""

    def __init__(
        self,
        senses_inventory: Dict[str, List[dict]],
        gloss_vectors: Dict[str, np.ndarray],
        input_dim: int = 768,
        proj_dim: int = 256,
        temperature: float = 1.0,
        encoder=None,
        layer_strategy: str = "last4_avg",
        seen_words: Optional[Sequence[str]] = None,
        use_zeroshot_for_unseen: bool = False,
    ) -> None:
        self.senses_inventory = senses_inventory
        self.gloss_vectors = gloss_vectors
        self.input_dim = input_dim
        self.proj_dim = proj_dim
        self.temperature = float(temperature)
        self.encoder = encoder
        self.layer_strategy = layer_strategy
        self.seen_words: set[str] = {w.lower() for w in (seen_words or ())}
        self.use_zeroshot_for_unseen: bool = bool(use_zeroshot_for_unseen)
        self.head = GlossBiEncoderHead(input_dim=input_dim, proj_dim=proj_dim)

    def fit(
        self,
        train_embeddings: np.ndarray,
        train_targets: Sequence[str],
        train_sense_ids: Sequence[str],
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 2e-3,
        weight_decay: float = 1e-2,
        seed: int = 42,
    ) -> List[float]:
        """Train shared projection heads using fast vectorized mini-batches."""
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.head = GlossBiEncoderHead(input_dim=self.input_dim, proj_dim=self.proj_dim)
        self.seen_words = {w.lower() for w in train_targets}
        self.head.train()
        optimizer = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=weight_decay)

        h_list: List[np.ndarray] = []
        g_list: List[np.ndarray] = []
        y_list: List[int] = []
        max_k = 0

        for emb, target, gold_sid in zip(train_embeddings, train_targets, train_sense_ids):
            senses = self.senses_inventory.get(target.lower(), [])
            sids = [s["sense_id"] for s in senses if s["sense_id"] in self.gloss_vectors]
            if gold_sid not in sids or len(sids) < 2:
                continue
            g_mat = np.stack([self.gloss_vectors[sid] for sid in sids], axis=0)
            max_k = max(max_k, g_mat.shape[0])
            h_list.append(emb)
            g_list.append(g_mat)
            y_list.append(sids.index(gold_sid))

        n = len(h_list)
        if n == 0:
            self.head.eval()
            return []

        h_tensor = torch.tensor(np.stack(h_list, axis=0), dtype=torch.float32)
        g_padded = np.zeros((n, max_k, self.input_dim), dtype=np.float32)
        g_mask = np.full((n, max_k), -1e9, dtype=np.float32)
        for i, gm in enumerate(g_list):
            k = gm.shape[0]
            g_padded[i, :k] = gm
            g_mask[i, :k] = 0.0

        g_tensor = torch.tensor(g_padded, dtype=torch.float32)
        mask_tensor = torch.tensor(g_mask, dtype=torch.float32)
        y_tensor = torch.tensor(y_list, dtype=torch.long)

        losses: List[float] = []
        for _ in range(epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                logits = self.head.score(h_tensor[idx], g_tensor[idx]) + mask_tensor[idx]
                loss = F.cross_entropy(logits, y_tensor[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            losses.append(epoch_loss / max(1, n_batches))

        self.head.eval()
        return losses

    def predict_from_vector(
        self,
        target_word: str,
        h_target: np.ndarray,
    ) -> WSDPrediction:
        """Predict sense from a pre-extracted contextual vector."""
        senses = self.senses_inventory.get(target_word.lower(), [])
        sids = [s["sense_id"] for s in senses if s["sense_id"] in self.gloss_vectors]
        if not sids:
            return WSDPrediction(sense_id=None, confidence=0.0, sense_scores={}, logits={})

        self.head.eval()
        with torch.no_grad():
            h_t = torch.tensor(h_target, dtype=torch.float32)
            g_t = torch.tensor(
                np.stack([self.gloss_vectors[sid] for sid in sids], axis=0),
                dtype=torch.float32,
            )
            if (
                self.use_zeroshot_for_unseen
                and self.seen_words
                and target_word.lower() not in self.seen_words
            ):
                scale = self.head.logit_scale.clamp(1.0, 30.0)
                raw_logits = (F.normalize(g_t, dim=-1) @ F.normalize(h_t, dim=-1)) * scale
            else:
                raw_logits = self.head.score(h_t, g_t)
            cal_probs = torch.softmax(raw_logits / max(self.temperature, 1e-3), dim=-1)

        logit_map = {sid: float(val) for sid, val in zip(sids, raw_logits.tolist())}
        prob_map = {sid: float(val) for sid, val in zip(sids, cal_probs.tolist())}
        best_sid = max(prob_map, key=prob_map.get)
        return WSDPrediction(
            sense_id=best_sid,
            confidence=prob_map[best_sid],
            sense_scores=prob_map,
            logits=logit_map,
        )

    def predict(self, aligned: AlignedInput) -> WSDPrediction:
        """Predict sense directly from AlignedInput (requires `self.encoder`)."""
        if self.encoder is None:
            raise RuntimeError("GlossWSDClassifier.predict() requires an encoder instance.")
        h_target = self.encoder.encode_target(aligned, layer_strategy=self.layer_strategy)
        return self.predict_from_vector(aligned.target_word, h_target)

    def save(self, path: Path | str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "input_dim": self.input_dim,
                "proj_dim": self.proj_dim,
                "temperature": self.temperature,
                "layer_strategy": self.layer_strategy,
                "seen_words": sorted(self.seen_words),
                "state_dict": self.head.state_dict(),
                "gloss_vectors": self.gloss_vectors,
            },
            out,
        )

    @classmethod
    def load(
        cls,
        path: Path | str,
        senses_inventory: Dict[str, List[dict]],
        encoder=None,
    ) -> "GlossWSDClassifier":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            senses_inventory=senses_inventory,
            gloss_vectors=ckpt["gloss_vectors"],
            input_dim=ckpt["input_dim"],
            proj_dim=ckpt["proj_dim"],
            temperature=ckpt.get("temperature", 1.0),
            encoder=encoder,
            layer_strategy=ckpt.get("layer_strategy", "last4_avg"),
            seen_words=ckpt.get("seen_words"),
        )
        obj.head.load_state_dict(ckpt["state_dict"])
        obj.head.eval()
        return obj
