"""Phase 5 WSD training, multi-seed evaluation (seen & unseen words), and calibration.

Evaluates:
1. Seen-word CV (Stratified 5-fold per sentence): Zero-Shot Gloss vs Prototype vs Gloss Bi-Encoder.
2. Unseen-word CV (Group 5-fold by target word): Zero-Shot Gloss vs Gloss Bi-Encoder.
3. Calibration: Temperature Scaling, ECE (before vs after), and Risk-Coverage curve (RQ3).
4. Saves final calibrated `model_artifacts/wsd_gloss_biencoder.pt` for Path B (Phase 6).

Usage:
    python research/experiments/train_eval_wsd.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.decision.calibration import (
    TemperatureScaler,
    compute_risk_coverage,
    expected_calibration_error,
    softmax_np,
)
from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.understanding.wsd_baselines import PrototypeWSDClassifier, ZeroShotGlossBaseline
from nlp_engine.understanding.wsd_gloss import (
    GlossWSDClassifier,
    encode_gloss_inventory,
    load_senses_inventory,
)


def load_or_encode_glosses(
    senses_inventory: Dict[str, List[dict]],
    model_name: str,
    layer_strategy: str,
    cache_path: Path,
) -> Dict[str, np.ndarray]:
    expected_sids = {s["sense_id"] for slist in senses_inventory.values() for s in slist}
    if cache_path.exists():
        data = np.load(cache_path)
        if expected_sids.issubset(set(data.files)):
            return {k: data[k] for k in data.files}

    print(
        f"[INFO] Encoding {len(expected_sids)} glosses with {model_name} ({layer_strategy}) ...",
        flush=True,
    )
    encoder = IndoBERTEncoder(model_name=model_name, load_mlm=False)
    gloss_vecs = encode_gloss_inventory(encoder, senses_inventory, layer_strategy=layer_strategy)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **gloss_vecs)
    print(f"[INFO] Cached gloss vectors -> {cache_path}")
    return gloss_vecs


def _compute_breakdown(
    y_true: List[str],
    y_pred: List[str],
    categories: List[str],
) -> Dict[str, dict]:
    out = {}
    for scope in ("overall", "homonym", "polysemy"):
        idxs = [i for i, c in enumerate(categories) if scope == "overall" or c == scope]
        if not idxs:
            continue
        t = [y_true[i] for i in idxs]
        p = [y_pred[i] for i in idxs]
        out[scope] = {
            "n": len(idxs),
            "accuracy": round(float(accuracy_score(t, p)), 4),
            "macro_f1": round(float(f1_score(t, p, average="macro", zero_division=0)), 4),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Phase 5 WSD models.")
    parser.add_argument("--data", type=Path, default=Path("research/dataset/wsd/bertual_wsd_silver.jsonl"))
    parser.add_argument("--senses", type=Path, default=Path("research/dataset/wsd/senses.jsonl"))
    parser.add_argument("--model", type=str, default=DEFAULT_INDOBERT_MODEL)
    parser.add_argument("--layer-strategy", type=str, default="last4_avg", choices=["last", "last4_avg"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 100, 2026])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("research/experiments/results/wsd_phase5_report.json"))
    parser.add_argument("--save-model", type=Path, default=Path("model_artifacts/wsd_gloss_biencoder.pt"))
    args = parser.parse_args()

    records = [
        json.loads(l)
        for l in args.data.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    senses_inv = load_senses_inventory(args.senses)

    safe_model = args.model.replace("/", "_")
    emb_cache = PROJECT_ROOT / f"model_artifacts/cache/emb_{safe_model}_{len(records)}.npz"
    if not emb_cache.exists():
        raise FileNotFoundError(
            f"Cached embeddings not found at {emb_cache}. Run probing_rq1_full.py first."
        )
    embeddings = np.load(emb_cache)[args.layer_strategy]

    n_senses = sum(len(v) for v in senses_inv.values())
    gloss_cache = PROJECT_ROOT / f"model_artifacts/cache/gloss_{safe_model}_{args.layer_strategy}_{n_senses}.npz"
    gloss_vecs = load_or_encode_glosses(senses_inv, args.model, args.layer_strategy, gloss_cache)

    targets = [r["target"] for r in records]
    y_true = [r["sense_id"] for r in records]
    categories = [r["category"] for r in records]

    # 1. Zero-shot Gloss Baseline (deterministic, works on seen & unseen)
    zs = ZeroShotGlossBaseline(senses_inv, gloss_vecs)
    zs_preds = [zs.predict_from_vector(t, emb) or "NONE" for t, emb in zip(targets, embeddings)]
    zs_report = _compute_breakdown(y_true, zs_preds, categories)

    # 2. Prototype Baseline (Stratified 5-fold CV on seen words)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proto_preds = [""] * len(records)
    for train_idx, val_idx in skf.split(embeddings, y_true):
        proto = PrototypeWSDClassifier()
        proto.fit(
            embeddings[train_idx],
            [targets[i] for i in train_idx],
            [y_true[i] for i in train_idx],
        )
        for i in val_idx:
            proto_preds[i] = proto.predict_from_vector(targets[i], embeddings[i]) or "NONE"
    proto_report = _compute_breakdown(y_true, proto_preds, categories)

    # 3. Gloss Bi-Encoder (Ours): Seen-word 5-fold CV across multiple seeds + Calibration
    seen_seed_accs: List[float] = []
    seen_seed_f1s: List[float] = []
    oof_logits_all: List[np.ndarray] = []
    oof_gold_idx_all: List[int] = []
    oof_raw_confs: List[float] = []
    oof_correct: List[bool] = []
    last_seen_preds = [""] * len(records)

    for seed in args.seeds:
        seed_preds = [""] * len(records)
        fold_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_idx, val_idx in fold_skf.split(embeddings, y_true):
            clf = GlossWSDClassifier(
                senses_inventory=senses_inv,
                gloss_vectors=gloss_vecs,
                input_dim=embeddings.shape[1],
                layer_strategy=args.layer_strategy,
            )
            clf.fit(
                embeddings[train_idx],
                [targets[i] for i in train_idx],
                [y_true[i] for i in train_idx],
                epochs=args.epochs,
                seed=seed,
            )
            for i in val_idx:
                pred = clf.predict_from_vector(targets[i], embeddings[i])
                seed_preds[i] = pred.sense_id or "NONE"
                if seed == args.seeds[0]:
                    sids = list(pred.logits.keys())
                    if y_true[i] in sids:
                        logits_arr = np.array([pred.logits[s] for s in sids], dtype=np.float64)
                        oof_logits_all.append(logits_arr)
                        oof_gold_idx_all.append(sids.index(y_true[i]))
                        oof_raw_confs.append(float(np.max(softmax_np(logits_arr))))
                        oof_correct.append(pred.sense_id == y_true[i])

        seen_seed_accs.append(float(accuracy_score(y_true, seed_preds)))
        seen_seed_f1s.append(float(f1_score(y_true, seed_preds, average="macro", zero_division=0)))
        if seed == args.seeds[0]:
            last_seen_preds = seed_preds

    seen_breakdown = _compute_breakdown(y_true, last_seen_preds, categories)

    # Temperature scaling fitted on OOF logits (nested split: fit on first half, eval ECE on second half)
    mid = len(oof_logits_all) // 2
    scaler = TemperatureScaler()
    fitted_temp = scaler.fit(oof_logits_all[:mid], oof_gold_idx_all[:mid])

    raw_ece = expected_calibration_error(oof_raw_confs[mid:], oof_correct[mid:])
    cal_confs = [float(np.max(scaler.calibrate_probs(lg))) for lg in oof_logits_all[mid:]]
    cal_ece = expected_calibration_error(cal_confs, oof_correct[mid:])
    rc_curve = compute_risk_coverage(cal_confs, oof_correct[mid:])

    # 4. Unseen-word Evaluation (Group 5-fold by target word: 6 unseen words per fold)
    unseen_seed_accs: List[float] = []
    unseen_seed_f1s: List[float] = []
    last_unseen_preds = [""] * len(records)
    gkf = GroupKFold(n_splits=5)

    for seed in args.seeds:
        u_preds = [""] * len(records)
        for train_idx, val_idx in gkf.split(embeddings, y_true, groups=targets):
            clf = GlossWSDClassifier(
                senses_inventory=senses_inv,
                gloss_vectors=gloss_vecs,
                input_dim=embeddings.shape[1],
                layer_strategy=args.layer_strategy,
            )
            clf.fit(
                embeddings[train_idx],
                [targets[i] for i in train_idx],
                [y_true[i] for i in train_idx],
                epochs=args.epochs,
                seed=seed,
            )
            for i in val_idx:
                pred = clf.predict_from_vector(targets[i], embeddings[i])
                u_preds[i] = pred.sense_id or "NONE"
        unseen_seed_accs.append(float(accuracy_score(y_true, u_preds)))
        unseen_seed_f1s.append(float(f1_score(y_true, u_preds, average="macro", zero_division=0)))
        if seed == args.seeds[0]:
            last_unseen_preds = u_preds

    unseen_breakdown = _compute_breakdown(y_true, last_unseen_preds, categories)

    # 5. Train & save final calibrated WSD model on all 616 items for Phase 6 (Path B)
    final_clf = GlossWSDClassifier(
        senses_inventory=senses_inv,
        gloss_vectors=gloss_vecs,
        input_dim=embeddings.shape[1],
        temperature=fitted_temp,
        layer_strategy=args.layer_strategy,
    )
    final_clf.fit(embeddings, targets, y_true, epochs=args.epochs, seed=args.seeds[0])
    final_clf.save(args.save_model)

    report = {
        "model_name": args.model,
        "layer_strategy": args.layer_strategy,
        "n_sentences": len(records),
        "seeds": args.seeds,
        "zero_shot_gloss_baseline": zs_report,
        "prototype_baseline_seen_cv": proto_report,
        "gloss_biencoder_seen_cv": {
            "mean_accuracy": round(float(np.mean(seen_seed_accs)), 4),
            "std_accuracy": round(float(np.std(seen_seed_accs)), 4),
            "mean_macro_f1": round(float(np.mean(seen_seed_f1s)), 4),
            "std_macro_f1": round(float(np.std(seen_seed_f1s)), 4),
            "breakdown_seed0": seen_breakdown,
        },
        "gloss_biencoder_unseen_words_cv": {
            "mean_accuracy": round(float(np.mean(unseen_seed_accs)), 4),
            "std_accuracy": round(float(np.std(unseen_seed_accs)), 4),
            "mean_macro_f1": round(float(np.mean(unseen_seed_f1s)), 4),
            "std_macro_f1": round(float(np.std(unseen_seed_f1s)), 4),
            "breakdown_seed0": unseen_breakdown,
        },
        "calibration_rq3": {
            "fitted_temperature": round(fitted_temp, 4),
            "ece_before_calibration": round(raw_ece, 4),
            "ece_after_calibration": round(cal_ece, 4),
            "risk_coverage_curve": rc_curve,
        },
        "saved_checkpoint": str(args.save_model),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved Phase 5 WSD report -> {args.output}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
