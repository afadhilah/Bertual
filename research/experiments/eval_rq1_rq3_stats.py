"""Paket 2 additional statistical & baseline experiments on the 100-word benchmark (1,805 WSD / 1,368 LS)."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.decision.calibration import TemperatureScaler, expected_calibration_error as compute_ece, compute_risk_coverage
from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier

CACHE_DIR = PROJECT_ROOT / "model_artifacts" / "cache"
OUT_JSON = PROJECT_ROOT / "research" / "experiments" / "results" / "rq1_rq3_statistical_tests.json"


def load_100word_data():
    g200 = np.load(CACHE_DIR / "gloss_indobenchmark_indobert-base-p1_last4_avg_200.npz")
    gloss_vecs = {k: g200[k].astype(np.float32) for k in g200.keys()}
    words100 = sorted({k.rsplit("_", 1)[0] for k in gloss_vecs.keys()})
    words100_set = set(words100)

    e1805 = np.load(CACHE_DIR / "emb_indobenchmark_indobert-base-p1_1805.npz")
    emb_last = e1805["last"].astype(np.float32)
    emb_last4 = e1805["last4_avg"].astype(np.float32)

    ls_all = [
        json.loads(line)
        for line in (PROJECT_ROOT / "research/dataset/ls/bertual_ls_silver.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    records = [r for r in ls_all if r["target"] in words100_set]
    assert len(records) == 1805, f"Expected 1805 records, got {len(records)}"

    # Build minimal senses_inventory for the 100 words
    senses_inv = defaultdict(list)
    for sid in sorted(gloss_vecs.keys()):
        w = sid.rsplit("_", 1)[0]
        senses_inv[w].append({"sense_id": sid, "gloss": sid, "label": sid, "upos": "NOUN"})
    return records, emb_last, emb_last4, gloss_vecs, dict(senses_inv)


def run_rq1_stats(records, emb_last, emb_last4):
    by_word = defaultdict(list)
    for i, r in enumerate(records):
        by_word[r["target"]].append(i)

    def _cosine_matrix(X):
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        Xn = X / norms
        return Xn @ Xn.T

    out = {}
    for layer_name, emb in [("last", emb_last), ("last4_avg", emb_last4)]:
        hom_margins, pol_margins = [], []
        hom_probes, pol_probes = [], []
        hom_maj, pol_maj = [], []
        all_maj_correct, all_n = 0, 0
        hom_maj_c, hom_n = 0, 0
        pol_maj_c, pol_n = 0, 0

        for w, idxs in sorted(by_word.items()):
            cat = records[idxs[0]]["category"]
            y = [records[i]["sense_id"] for i in idxs]
            counts = Counter(y)
            maj_acc = max(counts.values()) / len(y)
            all_maj_correct += max(counts.values())
            all_n += len(y)
            if cat == "homonym":
                hom_maj.append(maj_acc)
                hom_maj_c += max(counts.values())
                hom_n += len(y)
            else:
                pol_maj.append(maj_acc)
                pol_maj_c += max(counts.values())
                pol_n += len(y)

            X = emb[idxs]
            sim = _cosine_matrix(X)
            intra, inter = [], []
            n = len(idxs)
            for a in range(n):
                for b in range(a + 1, n):
                    if y[a] == y[b]:
                        intra.append(sim[a, b])
                    else:
                        inter.append(sim[a, b])
            margin = float(np.mean(intra) - np.mean(inter)) if intra and inter else 0.0

            # 5-fold stratified probe
            min_c = min(counts.values())
            n_splits = min(5, min_c)
            if n_splits >= 2:
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                preds = np.empty(len(y), dtype=object)
                y_arr = np.array(y)
                for tr, va in skf.split(X, y_arr):
                    clf = LogisticRegression(max_iter=1000, C=1.0)
                    clf.fit(X[tr], y_arr[tr])
                    preds[va] = clf.predict(X[va])
                probe_acc = float(np.mean(preds == y_arr))
            else:
                probe_acc = maj_acc

            if cat == "homonym":
                hom_margins.append(margin)
                hom_probes.append(probe_acc)
            else:
                pol_margins.append(margin)
                pol_probes.append(probe_acc)

        u_m, p_m = mannwhitneyu(hom_margins, pol_margins, alternative="greater")
        u_p, p_p = mannwhitneyu(hom_probes, pol_probes, alternative="greater")
        out[layer_name] = {
            "majority_macro_overall": round(float(np.mean(hom_maj + pol_maj)), 4),
            "majority_macro_homonym": round(float(np.mean(hom_maj)), 4),
            "majority_macro_polysemy": round(float(np.mean(pol_maj)), 4),
            "majority_micro_overall": round(all_maj_correct / all_n, 4),
            "majority_micro_homonym": round(hom_maj_c / hom_n, 4),
            "majority_micro_polysemy": round(pol_maj_c / pol_n, 4),
            "margin_hom_mean": round(float(np.mean(hom_margins)), 4),
            "margin_pol_mean": round(float(np.mean(pol_margins)), 4),
            "margin_mwu_u": round(float(u_m), 2),
            "margin_mwu_p": float(f"{p_m:.4e}"),
            "probe_hom_mean": round(float(np.mean(hom_probes)), 4),
            "probe_pol_mean": round(float(np.mean(pol_probes)), 4),
            "probe_mwu_u": round(float(u_p), 2),
            "probe_mwu_p": float(f"{p_p:.4e}"),
        }
    return out


def compute_reliability_bins(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            bins.append({
                "bin_center": round(float((lo + hi) / 2), 3),
                "mean_conf": round(float(probs[mask].mean()), 4),
                "accuracy": round(float(correct[mask].mean()), 4),
                "count": cnt,
            })
    return bins


def run_rq3_calibration_stats(records, emb_last4, gloss_vecs, senses_inv):
    words = [r["target"] for r in records]
    y_true = [r["sense_id"] for r in records]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_logits = [None] * len(records)
    oof_sids = [None] * len(records)
    for tr_idx, va_idx in skf.split(emb_last4, words):
        clf = GlossWSDClassifier(senses_inventory=senses_inv, gloss_vectors=gloss_vecs)
        clf.fit(
            emb_last4[tr_idx],
            [words[i] for i in tr_idx],
            [y_true[i] for i in tr_idx],
            epochs=30,
            lr=1e-3,
            batch_size=32,
            seed=42,
        )
        for i in va_idx:
            pred = clf.predict_from_vector(words[i], emb_last4[i])
            sids = list(pred.logits.keys())
            logits = [pred.logits[s] for s in sids]
            oof_logits[i] = logits
            oof_sids[i] = sids

    # Split 50/50 into calibration fit and held-out eval (n=903)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(records))
    mid = len(records) // 2
    fit_idx = perm[:mid]
    eval_idx = perm[mid:]

    def _to_arrays(indices, T=1.0):
        max_probs, correct = [], []
        for i in indices:
            lg = np.array(oof_logits[i], dtype=np.float64) / T
            lg = lg - lg.max()
            p = np.exp(lg) / np.exp(lg).sum()
            pred_idx = int(np.argmax(p))
            max_probs.append(float(p[pred_idx]))
            correct.append(1.0 if oof_sids[i][pred_idx] == y_true[i] else 0.0)
        return np.array(max_probs), np.array(correct)

    # Fit temperature
    scaler = TemperatureScaler()
    fit_logits_list = [np.array(oof_logits[i], dtype=np.float64) for i in fit_idx]
    fit_labels = [oof_sids[i].index(y_true[i]) for i in fit_idx]
    T_opt = scaler.fit(fit_logits_list, fit_labels)

    p_raw, c_eval = _to_arrays(eval_idx, T=1.0)
    p_cal, _ = _to_arrays(eval_idx, T=T_opt)

    ece_raw = float(compute_ece(p_raw, c_eval, n_bins=10))
    ece_cal = float(compute_ece(p_cal, c_eval, n_bins=10))

    # 2000-resample paired bootstrap CI for ECE_raw, ECE_cal, and delta
    B = 2000
    n_ev = len(eval_idx)
    b_raw, b_cal, b_diff = np.empty(B), np.empty(B), np.empty(B)
    for b in range(B):
        idx_b = rng.integers(0, n_ev, size=n_ev)
        er = float(compute_ece(p_raw[idx_b], c_eval[idx_b], n_bins=10))
        ec = float(compute_ece(p_cal[idx_b], c_eval[idx_b], n_bins=10))
        b_raw[b], b_cal[b], b_diff[b] = er, ec, er - ec

    # Verify rank-order correlation (Spearman) between p_raw and p_cal
    from scipy.stats import spearmanr
    rho, _ = spearmanr(p_raw, p_cal)

    return {
        "n_eval": int(n_ev),
        "T_opt": round(float(T_opt), 4),
        "ece_raw": round(ece_raw, 4),
        "ece_raw_ci95": [round(float(np.percentile(b_raw, 2.5)), 4), round(float(np.percentile(b_raw, 97.5)), 4)],
        "ece_cal": round(ece_cal, 4),
        "ece_cal_ci95": [round(float(np.percentile(b_cal, 2.5)), 4), round(float(np.percentile(b_cal, 97.5)), 4)],
        "ece_diff": round(ece_raw - ece_cal, 4),
        "ece_diff_ci95": [round(float(np.percentile(b_diff, 2.5)), 4), round(float(np.percentile(b_diff, 97.5)), 4)],
        "ece_diff_p_boot": round(float(np.mean(b_diff <= 0.0)), 4),
        "spearman_raw_vs_cal": round(float(rho), 6),
        "reliability_raw": compute_reliability_bins(p_raw, c_eval, n_bins=10),
        "reliability_cal": compute_reliability_bins(p_cal, c_eval, n_bins=10),
        "rc_cal": [
            {
                "tau": t,
                "cov": round(float((p_cal >= t).mean()), 4),
                "risk": round(float(1.0 - c_eval[p_cal >= t].mean()), 4) if (p_cal >= t).any() else 0.0,
            }
            for t in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        ],
        "rc_raw": [
            {
                "tau": t,
                "cov": round(float((p_raw >= t).mean()), 4),
                "risk": round(float(1.0 - c_eval[p_raw >= t].mean()), 4) if (p_raw >= t).any() else 0.0,
            }
            for t in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        ],
    }


def main():
    t0 = time.time()
    print("CUDA available:", torch.cuda.is_available())
    records, emb_last, emb_last4, gloss_vecs, senses_inv = load_100word_data()
    print(f"Loaded {len(records)} records in {time.time()-t0:.1f}s")

    rq1 = run_rq1_stats(records, emb_last, emb_last4)
    print("RQ1:", json.dumps(rq1, indent=2))

    rq3 = run_rq3_calibration_stats(records, emb_last4, gloss_vecs, senses_inv)
    print("RQ3:", json.dumps(rq3, indent=2))

    OUT_JSON.write_text(json.dumps({"rq1": rq1, "rq3": rq3}, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
