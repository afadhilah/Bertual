"""Full RQ1 contextual probing across all 30 words in BERTual-WSD (local CPU friendly).

Extracts contextual target embeddings (`last` and `last4_avg`) with disk caching (`.npy`),
computes per-word intra-sense vs inter-sense cosine similarity, cosine margin, and
Stratified CV linear probe accuracy, broken down by homonym vs polysemy.

Usage:
    python research/experiments/probing_rq1_full.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.ranking.scoring import cosine_similarity


def extract_all_embeddings(
    encoder: IndoBERTEncoder,
    records: List[dict],
    cache_path: Path,
) -> Dict[str, np.ndarray]:
    """Extract both `last` and `last4_avg` embeddings in a single pass with `.npz` caching."""
    if cache_path.exists():
        cached = np.load(cache_path)
        if len(cached["last"]) == len(records):
            print(f"[INFO] Loaded cached embeddings from {cache_path}")
            return {"last": cached["last"], "last4_avg": cached["last4_avg"]}

    last_vecs: List[np.ndarray] = []
    last4_vecs: List[np.ndarray] = []

    for i, rec in enumerate(records, start=1):
        aligned = encoder.align(
            rec["sentence"],
            int(rec["target_index"]),
            expected_target_word=rec["target"],
        )
        encoded = encoder.tokenizer(
            aligned.normalized_sentence,
            return_tensors="pt",
            add_special_tokens=True,
            truncation=True,
            max_length=512,
        ).to(encoder.device)

        with torch.no_grad():
            outputs = encoder.encoder(**encoded, output_hidden_states=True)
            h_last = outputs.last_hidden_state[0]
            h_last4 = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0)[0]

        s, e = aligned.subtoken_span
        last_vecs.append(h_last[s:e].mean(dim=0).cpu().numpy())
        last4_vecs.append(h_last4[s:e].mean(dim=0).cpu().numpy())
        if i % 100 == 0 or i == len(records):
            print(f"  [INFO] Encoded {i}/{len(records)} sentences...", flush=True)

    arr_last = np.vstack(last_vecs)
    arr_last4 = np.vstack(last4_vecs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, last=arr_last, last4_avg=arr_last4)
    print(f"[INFO] Cached embeddings to {cache_path}")
    return {"last": arr_last, "last4_avg": arr_last4}


def evaluate_probing_matrix(
    embeddings: np.ndarray,
    records: List[dict],
) -> Dict[str, object]:
    """Compute per-word and category-level (homonym vs polysemy) probing metrics."""
    by_word: Dict[str, List[int]] = defaultdict(list)
    word_cat: Dict[str, str] = {}
    for idx, rec in enumerate(records):
        w = rec["target"]
        by_word[w].append(idx)
        word_cat[w] = rec["category"]

    per_word_metrics: Dict[str, dict] = {}
    cat_agg: Dict[str, List[dict]] = defaultdict(list)

    for word, idxs in sorted(by_word.items()):
        sub_emb = embeddings[idxs]
        labels = [records[i]["sense_id"] for i in idxs]

        intra: List[float] = []
        inter: List[float] = []
        for a in range(len(labels)):
            for b in range(a + 1, len(labels)):
                sim = cosine_similarity(sub_emb[a], sub_emb[b])
                if labels[a] == labels[b]:
                    intra.append(sim)
                else:
                    inter.append(sim)

        mean_intra = float(np.mean(intra)) if intra else 0.0
        mean_inter = float(np.mean(inter)) if inter else 0.0
        margin = mean_intra - mean_inter

        # Stratified K-fold linear probe (k = min(5, smallest_class_count))
        unique = sorted(set(labels))
        min_count = min(labels.count(c) for c in unique)
        linear_acc = None
        if len(unique) >= 2 and min_count >= 2:
            k = min(5, min_count)
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
            clf = LogisticRegression(max_iter=1000)
            linear_acc = float(np.mean(cross_val_score(clf, sub_emb, labels, cv=cv)))

        row = {
            "category": word_cat[word],
            "n": len(idxs),
            "n_senses": len(unique),
            "intra_cosine": round(mean_intra, 4),
            "inter_cosine": round(mean_inter, 4),
            "margin": round(margin, 4),
            "linear_probe_acc": round(linear_acc, 4) if linear_acc is not None else None,
        }
        per_word_metrics[word] = row
        cat_agg[word_cat[word]].append(row)
        cat_agg["overall"].append(row)

    summary = {}
    for cat, rows in cat_agg.items():
        accs = [r["linear_probe_acc"] for r in rows if r["linear_probe_acc"] is not None]
        summary[cat] = {
            "n_words": len(rows),
            "mean_intra_cosine": round(float(np.mean([r["intra_cosine"] for r in rows])), 4),
            "mean_inter_cosine": round(float(np.mean([r["inter_cosine"] for r in rows])), 4),
            "mean_margin": round(float(np.mean([r["margin"] for r in rows])), 4),
            "mean_linear_probe_acc": round(float(np.mean(accs)), 4) if accs else None,
            "n_words_linear_eval": len(accs),
        }

    return {"summary": summary, "per_word": per_word_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RQ1 probing across all 30 words.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("research/dataset/wsd/bertual_wsd_silver.jsonl"),
    )
    parser.add_argument("--model", type=str, default=DEFAULT_INDOBERT_MODEL)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/experiments/results/rq1_probing_full.json"),
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    safe_model = args.model.replace("/", "_")
    cache_path = PROJECT_ROOT / f"model_artifacts/cache/emb_{safe_model}_{len(records)}.npz"

    print(f"[INFO] Running full RQ1 probing on {len(records)} items with {args.model} ...")
    encoder = IndoBERTEncoder(model_name=args.model, load_mlm=False)
    emb_dict = extract_all_embeddings(encoder, records, cache_path)

    report = {
        "model_name": args.model,
        "dataset": str(args.data),
        "n_sentences": len(records),
        "strategies": {
            strat: evaluate_probing_matrix(emb_dict[strat], records)
            for strat in ("last", "last4_avg")
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved full RQ1 report -> {args.output}")
    for strat in ("last", "last4_avg"):
        print(f"=== Strategy: {strat} ===")
        print(json.dumps(report["strategies"][strat]["summary"], indent=2))


if __name__ == "__main__":
    main()
