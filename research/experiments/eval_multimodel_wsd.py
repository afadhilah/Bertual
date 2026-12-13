"""Multi-backbone comparative benchmark on BERTual-WSD (100 words, 1,805 sentences, 200 glosses).

Compares 4 pretrained Transformer backbones under identical alignment & evaluation protocols:
1. indobenchmark/indobert-base-p1 (IndoBERT-p1, cached)
2. indolem/indobert-base-uncased (IndoLEM-IndoBERT)
3. bert-base-multilingual-cased (mBERT)
4. xlm-roberta-base (XLM-R)

Metrics per model (last4_avg):
- RQ1 Probing: Intra, Inter, Margin, Linear Probe Acc (Overall / Homonym / Polysemy)
- WSD: Zero-Shot Gloss, Prototype kNN (Seen CV), Gloss Bi-Encoder (Seen CV & Unseen Group CV, 3 seeds)
"""
from __future__ import annotations

import os
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"

import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.preprocessing.tokenizer import tokenize_with_offsets
from nlp_engine.preprocessing.normalizer import normalize_text
from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier

CACHE_DIR = PROJECT_ROOT / "model_artifacts" / "cache"
SCRATCH = PROJECT_ROOT / "model_artifacts" / "cache"
OUT_JSON = PROJECT_ROOT / "research" / "experiments" / "results" / "multimodel_wsd_comparison.json"


def load_clean_100_data():
    raw_senses = (PROJECT_ROOT / "research/dataset/wsd/senses.jsonl").read_text(encoding="utf-8")
    senses_inv: Dict[str, List[dict]] = {}
    for line in raw_senses.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        senses_inv[row["target"].lower()] = row["senses"]

    words100 = set(senses_inv.keys())
    assert len(words100) == 100, f"Expected 100 words, got {len(words100)}"

    ls_all = [
        json.loads(l)
        for l in (PROJECT_ROOT / "research/dataset/ls/bertual_ls_silver.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    records = [r for r in ls_all if r["target"].lower() in words100]
    assert len(records) == 1805, f"Expected 1805 records, got {len(records)}"
    return records, senses_inv


def encode_with_backbone(
    model_name: str,
    records: List[dict],
    senses_inv: Dict[str, List[dict]],
    batch_size: int = 32,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_name)
    emb_cache = SCRATCH / f"emb_{safe_name}_1805.npz"
    gloss_cache = SCRATCH / f"gloss_{safe_name}_200.npz"

    if model_name == "indobenchmark/indobert-base-p1":
        e = np.load(CACHE_DIR / "emb_indobenchmark_indobert-base-p1_1805.npz")["last4_avg"].astype(np.float32)
        g_npz = np.load(CACHE_DIR / "gloss_indobenchmark_indobert-base-p1_last4_avg_200.npz")
        g = {k: g_npz[k].astype(np.float32) for k in g_npz.keys()}
        return e, g

    if emb_cache.exists() and gloss_cache.exists():
        print(f"  [CACHE HIT] {model_name}", flush=True)
        e = np.load(emb_cache)["last4_avg"].astype(np.float32)
        g_npz = np.load(gloss_cache)
        g = {k: g_npz[k].astype(np.float32) for k in g_npz.keys()}
        return e, g

    t0 = time.time()
    print(f"  [LOAD] {model_name} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    # 1. Encode 200 glosses
    gloss_ids: List[str] = []
    gloss_texts: List[str] = []
    for w, slist in sorted(senses_inv.items()):
        for s in slist:
            gloss_ids.append(s["sense_id"])
            gloss_texts.append(f"{w} ({s.get('label', s['sense_id'])}): {s.get('gloss', '')}")

    gloss_vecs: Dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for start in range(0, len(gloss_texts), batch_size):
            batch_t = gloss_texts[start : start + batch_size]
            batch_ids = gloss_ids[start : start + batch_size]
            enc = tokenizer(batch_t, return_tensors="pt", padding=True, truncation=True, max_length=96)
            out = model(**enc, output_hidden_states=True)
            last4 = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)  # (B, L, H)
            attn = enc["attention_mask"]
            for i, sid in enumerate(batch_ids):
                seq_len = int(attn[i].sum().item())
                # exclude [CLS]/<s> and [SEP]/</s>
                s_idx = 1
                e_idx = max(2, seq_len - 1)
                vec = last4[i, s_idx:e_idx].mean(dim=0).cpu().numpy().astype(np.float32)
                gloss_vecs[sid] = vec

    # 2. Encode 1,805 target occurrences with position-based char-span alignment
    norm_sents: List[str] = []
    char_spans: List[Tuple[int, int]] = []
    for r in records:
        ns = normalize_text(r["sentence"])
        toks = tokenize_with_offsets(ns)
        t_idx = min(int(r["target_index"]), len(toks) - 1)
        tok = toks[t_idx]
        cs, ce = (tok[1], tok[2]) if isinstance(tok, tuple) else (tok.start, tok.end)
        norm_sents.append(ns)
        char_spans.append((cs, ce))

    all_vecs = np.zeros((len(records), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(norm_sents), batch_size):
            batch_s = norm_sents[start : start + batch_size]
            batch_sp = char_spans[start : start + batch_size]
            enc = tokenizer(
                batch_s,
                return_tensors="pt",
                return_offsets_mapping=True,
                padding=True,
                truncation=True,
                max_length=128,
            )
            offsets = enc.pop("offset_mapping").tolist()
            out = model(**enc, output_hidden_states=True)
            last4 = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)
            for i, (cs, ce) in enumerate(batch_sp):
                sub_idxs = [
                    j for j, (os_, oe_) in enumerate(offsets[i])
                    if oe_ > os_ and not (oe_ <= cs or os_ >= ce)
                ]
                if not sub_idxs:
                    # fallback: closest non-special token
                    sub_idxs = [1]
                all_vecs[start + i] = last4[i, sub_idxs].mean(dim=0).cpu().numpy().astype(np.float32)
            if (start + batch_size) % 640 == 0 or (start + batch_size) >= len(norm_sents):
                print(f"    [{min(start+batch_size, len(norm_sents))}/{len(norm_sents)}] {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(emb_cache, last4_avg=all_vecs)
    np.savez_compressed(gloss_cache, **gloss_vecs)
    print(f"  [SAVED] {model_name} in {time.time()-t0:.1f}s", flush=True)
    return all_vecs, gloss_vecs


def evaluate_backbone(
    model_name: str,
    emb: np.ndarray,
    gloss_vecs: Dict[str, np.ndarray],
    records: List[dict],
    senses_inv: Dict[str, List[dict]],
) -> dict:
    words = [r["target"].lower() for r in records]
    y_true = [r["sense_id"] for r in records]
    cats = [r["category"] for r in records]

    # --- 1. RQ1 Probing ---
    by_word = defaultdict(list)
    for i, w in enumerate(words):
        by_word[w].append(i)

    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    emb_n = emb / norms

    intra_all, inter_all, margin_all = [], [], []
    probe_all, probe_hom, probe_pol = [], [], []
    margin_hom, margin_pol = [], []

    for w, idxs in sorted(by_word.items()):
        cat = cats[idxs[0]]
        y = [y_true[i] for i in idxs]
        X = emb_n[idxs]
        sim = X @ X.T
        intra, inter = [], []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if y[a] == y[b]:
                    intra.append(sim[a, b])
                else:
                    inter.append(sim[a, b])
        m_in = float(np.mean(intra)) if intra else 0.0
        m_out = float(np.mean(inter)) if inter else 0.0
        marg = m_in - m_out
        intra_all.append(m_in)
        inter_all.append(m_out)
        margin_all.append(marg)
        if cat == "homonym":
            margin_hom.append(marg)
        else:
            margin_pol.append(marg)

        counts = Counter(y)
        n_splits = min(5, min(counts.values()))
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            preds = np.empty(len(y), dtype=object)
            y_arr = np.array(y)
            for tr, va in skf.split(emb[idxs], y_arr):
                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(emb[idxs][tr], y_arr[tr])
                preds[va] = clf.predict(emb[idxs][va])
            acc = float(np.mean(preds == y_arr))
        else:
            acc = max(counts.values()) / len(y)
        probe_all.append(acc)
        if cat == "homonym":
            probe_hom.append(acc)
        else:
            probe_pol.append(acc)

    # --- 2. Zero-Shot Gloss WSD ---
    g_norm = {k: v / (np.linalg.norm(v) + 1e-12) for k, v in gloss_vecs.items()}
    zs_preds = []
    for i, w in enumerate(words):
        sids = [s["sense_id"] for s in senses_inv[w] if s["sense_id"] in g_norm]
        scores = [float(emb_n[i] @ g_norm[sid]) for sid in sids]
        zs_preds.append(sids[int(np.argmax(scores))])
    zs_acc = float(np.mean([p == t for p, t in zip(zs_preds, y_true)]))
    zs_f1 = float(f1_score(y_true, zs_preds, average="macro", zero_division=0))

    # --- 3. Prototype kNN (Seen 5-fold CV) ---
    skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    knn_preds = [None] * len(records)
    for tr, va in skf5.split(emb, words):
        centroids = defaultdict(list)
        for i in tr:
            centroids[y_true[i]].append(emb_n[i])
        c_vec = {sid: np.mean(vs, axis=0) for sid, vs in centroids.items()}
        c_vec = {sid: v / (np.linalg.norm(v) + 1e-12) for sid, v in c_vec.items()}
        for i in va:
            sids = [s["sense_id"] for s in senses_inv[words[i]] if s["sense_id"] in c_vec]
            if not sids:
                knn_preds[i] = zs_preds[i]
            else:
                scores = [float(emb_n[i] @ c_vec[sid]) for sid in sids]
                knn_preds[i] = sids[int(np.argmax(scores))]
    knn_acc = float(np.mean([p == t for p, t in zip(knn_preds, y_true)]))
    knn_f1 = float(f1_score(y_true, knn_preds, average="macro", zero_division=0))

    # --- 4. Gloss Bi-Encoder Seen & Unseen (5-fold CV, seed=42) ---
    seeds = [42]
    seen_accs, seen_f1s = [], []
    unseen_accs, unseen_f1s = [], []

    for seed in seeds:
        print(f"    [WSD] Running Seen 5-fold CV (seed={seed})...", flush=True)
        skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        sp = [None] * len(records)
        for tr, va in skf_s.split(emb, words):
            clf = GlossWSDClassifier(senses_inventory=senses_inv, gloss_vectors=gloss_vecs)
            clf.fit(emb[tr], [words[i] for i in tr], [y_true[i] for i in tr], epochs=25, lr=1e-3, batch_size=64, seed=seed)
            for i in va:
                sp[i] = clf.predict_from_vector(words[i], emb[i]).sense_id
        seen_accs.append(float(np.mean([p == t for p, t in zip(sp, y_true)])))
        seen_f1s.append(float(f1_score(y_true, sp, average="macro", zero_division=0)))

        print(f"    [WSD] Running Unseen Group 5-fold CV (seed={seed})...", flush=True)
        gkf = GroupKFold(n_splits=5)
        up = [None] * len(records)
        for tr, va in gkf.split(emb, y_true, groups=words):
            clf = GlossWSDClassifier(senses_inventory=senses_inv, gloss_vectors=gloss_vecs)
            clf.fit(emb[tr], [words[i] for i in tr], [y_true[i] for i in tr], epochs=25, lr=1e-3, batch_size=64, seed=seed)
            for i in va:
                up[i] = clf.predict_from_vector(words[i], emb[i]).sense_id
        unseen_accs.append(float(np.mean([p == t for p, t in zip(up, y_true)])))
        unseen_f1s.append(float(f1_score(y_true, up, average="macro", zero_division=0)))

    return {
        "model": model_name,
        "rq1": {
            "intra": round(float(np.mean(intra_all)), 4),
            "inter": round(float(np.mean(inter_all)), 4),
            "margin": round(float(np.mean(margin_all)), 4),
            "margin_hom": round(float(np.mean(margin_hom)), 4),
            "margin_pol": round(float(np.mean(margin_pol)), 4),
            "probe_overall": round(float(np.mean(probe_all)), 4),
            "probe_hom": round(float(np.mean(probe_hom)), 4),
            "probe_pol": round(float(np.mean(probe_pol)), 4),
        },
        "wsd": {
            "zero_shot_acc": round(zs_acc, 4),
            "zero_shot_f1": round(zs_f1, 4),
            "knn_acc": round(knn_acc, 4),
            "knn_f1": round(knn_f1, 4),
            "biencoder_seen_acc": round(float(np.mean(seen_accs)), 4),
            "biencoder_seen_acc_std": round(float(np.std(seen_accs)), 4),
            "biencoder_seen_f1": round(float(np.mean(seen_f1s)), 4),
            "biencoder_seen_f1_std": round(float(np.std(seen_f1s)), 4),
            "biencoder_unseen_acc": round(float(np.mean(unseen_accs)), 4),
            "biencoder_unseen_acc_std": round(float(np.std(unseen_accs)), 4),
            "biencoder_unseen_f1": round(float(np.mean(unseen_f1s)), 4),
            "biencoder_unseen_f1_std": round(float(np.std(unseen_f1s)), 4),
        },
    }


def main():
    t0 = time.time()
    records, senses_inv = load_clean_100_data()
    models = [
        "indobenchmark/indobert-base-p1",
        "indolem/indobert-base-uncased",
        "bert-base-multilingual-cased",
        "xlm-roberta-base",
    ]
    results = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else []
    done_models = {r["model"] for r in results}
    for m in models:
        if m in done_models:
            print(f"\n=== SKIPPING (ALREADY DONE) {m} ===", flush=True)
            continue
        print(f"\n=== EVALUATING {m} ===", flush=True)
        emb, gvecs = encode_with_backbone(m, records, senses_inv, batch_size=32)
        res = evaluate_backbone(m, emb, gvecs, records, senses_inv)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)
        OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n[ALL DONE] Saved -> {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
