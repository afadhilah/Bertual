"""Quick RQ1 feasibility probe: intra-sense vs inter-sense cosine, PCA, and linear separability.

Usage:
    python research/experiments/probing_rq1.py --data research/dataset/wsd/pilot_sample.jsonl --target-word bisa
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_score

from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.ranking.scoring import cosine_similarity


def compute_sense_separability(
    embeddings: np.ndarray, labels: List[str]
) -> Dict[str, object]:
    """Compute intra-sense vs inter-sense cosine similarity, 2D PCA, and LOO linear probe."""
    intra: List[float] = []
    inter: List[float] = []

    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            if labels[i] == labels[j]:
                intra.append(sim)
            else:
                inter.append(sim)

    mean_intra = float(np.mean(intra)) if intra else 0.0
    mean_inter = float(np.mean(inter)) if inter else 0.0

    # PCA 2D projection
    n_components = min(2, embeddings.shape[0], embeddings.shape[1])
    pca_coords = (
        PCA(n_components=n_components).fit_transform(embeddings).tolist()
        if n_components >= 1
        else []
    )

    # Linear probe (Leave-One-Out when sample size is small and >= 2 classes exist)
    linear_acc: Optional[float] = None
    unique_labels = sorted(set(labels))
    if len(unique_labels) >= 2 and all(labels.count(c) >= 2 for c in unique_labels):
        clf = LogisticRegression(max_iter=1000)
        scores = cross_val_score(clf, embeddings, labels, cv=LeaveOneOut())
        linear_acc = round(float(np.mean(scores)), 4)

    return {
        "n_samples": n,
        "senses": unique_labels,
        "mean_intra_sense_cosine": round(mean_intra, 4),
        "mean_inter_sense_cosine": round(mean_inter, 4),
        "cosine_margin": round(mean_intra - mean_inter, 4),
        "linear_probe_loo_accuracy": linear_acc,
        "pca_2d": pca_coords,
    }


def run_probe(
    data_path: Path,
    model_name: str,
    target_word: Optional[str],
    output_path: Path,
) -> Dict[str, object]:
    records = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if target_word:
        records = [
            r
            for r in records
            if (r.get("target") or r.get("target_word", "")).lower() == target_word.lower()
        ]
    if not records:
        raise ValueError(f"No records found for target_word={target_word!r} in {data_path}")

    encoder = IndoBERTEncoder(model_name=model_name, load_mlm=False)
    report: Dict[str, object] = {
        "model_name": model_name,
        "target_word": target_word or "ALL",
        "strategies": {},
    }

    for strategy in ("last", "last4_avg"):
        vecs = []
        labels = []
        for rec in records:
            t_word = rec.get("target") or rec.get("target_word")
            aligned = encoder.align(
                rec["sentence"],
                int(rec["target_index"]),
                expected_target_word=t_word,
            )
            vecs.append(encoder.encode_target(aligned, layer_strategy=strategy))
            labels.append(rec["sense_id"])
        emb_matrix = np.vstack(vecs)
        report["strategies"][strategy] = compute_sense_separability(emb_matrix, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quick RQ1 contextual probing.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("research/dataset/wsd/pilot_sample.jsonl"),
    )
    parser.add_argument("--model", type=str, default=DEFAULT_INDOBERT_MODEL)
    parser.add_argument("--target-word", type=str, default="bisa")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/experiments/results/probing_rq1_bisa.json"),
    )
    args = parser.parse_args()
    run_probe(args.data, args.model, args.target_word, args.output)


if __name__ == "__main__":
    main()
