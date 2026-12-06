"""WSD comparison baselines: Zero-Shot Gloss Cosine & Prototype (Nearest Centroid)."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from nlp_engine.ranking.scoring import cosine_similarity


class ZeroShotGlossBaseline:
    """Predicts sense by raw cosine similarity between h_target and gloss vector (no training)."""

    def __init__(
        self,
        senses_inventory: Dict[str, List[dict]],
        gloss_vectors: Dict[str, np.ndarray],
    ) -> None:
        self.senses_inventory = senses_inventory
        self.gloss_vectors = gloss_vectors

    def predict_from_vector(self, target_word: str, h_target: np.ndarray) -> Optional[str]:
        senses = self.senses_inventory.get(target_word.lower(), [])
        sids = [s["sense_id"] for s in senses if s["sense_id"] in self.gloss_vectors]
        if not sids:
            return None
        scores = {sid: cosine_similarity(h_target, self.gloss_vectors[sid]) for sid in sids}
        return max(scores, key=scores.get)


class PrototypeWSDClassifier:
    """Nearest-centroid (prototype) baseline over contextual embeddings (seen words only)."""

    def __init__(self) -> None:
        self.prototypes: Dict[str, Dict[str, np.ndarray]] = {}

    def fit(
        self,
        train_embeddings: np.ndarray,
        train_targets: Sequence[str],
        train_sense_ids: Sequence[str],
    ) -> None:
        grouped: Dict[str, Dict[str, List[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
        for emb, target, sid in zip(train_embeddings, train_targets, train_sense_ids):
            grouped[target.lower()][sid].append(emb)

        self.prototypes = {
            word: {sid: np.mean(np.stack(vecs, axis=0), axis=0) for sid, vecs in s_map.items()}
            for word, s_map in grouped.items()
        }

    def predict_from_vector(self, target_word: str, h_target: np.ndarray) -> Optional[str]:
        s_map = self.prototypes.get(target_word.lower())
        if not s_map:
            return None
        scores = {sid: cosine_similarity(h_target, proto) for sid, proto in s_map.items()}
        return max(scores, key=scores.get)
