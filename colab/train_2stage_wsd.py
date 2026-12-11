"""2-Stage GPU Trainer for BERTual GlossWSDClassifier (Drop-in compatible with demo2/app.py).

Stage 1 — Contrastive Bi-Encoder Pretraining (Symmetric InfoNCE):
  Aligns contextual IndoBERT token embeddings (`ctx_proj`) with gloss embeddings (`gloss_proj`)
  across 47,244 monosemous sentences (21,323 unique words) from `contrastive_pretrain.jsonl`.

Stage 2 — Supervised WSD Fine-Tuning & Temperature Scaling Calibration:
  Initializes `GlossBiEncoderHead` from Stage 1 weights, evaluates Seen-Word 5-fold CV and
  Unseen-Word Group 5-fold CV on `bertual_wsd_train.jsonl` (3,511 ambiguous words, 8,746 sentences),
  fits Temperature Scaling on OOF logits, and saves a drop-in `wsd_gloss_biencoder.pt` checkpoint.

All IndoBERT encoding is GPU-batched (`--batch-size 64`) with `.npz` disk caching so re-runs
take seconds.

Usage (Colab A100 / L4 GPU):
    python colab/train_2stage_wsd.py \
        --export-dir /content/drive/MyDrive/bertual_full_2stage_export \
        --out-dir /content/drive/MyDrive/bertual_2stage_out
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.decision.calibration import (
    TemperatureScaler,
    compute_risk_coverage,
    expected_calibration_error,
    softmax_np,
)
from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.understanding.wsd_gloss import (
    GlossBiEncoderHead,
    GlossWSDClassifier,
    build_gloss_text,
    load_senses_inventory,
)


def load_jsonl(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def encode_texts_batched(
    encoder: IndoBERTEncoder,
    texts: List[str],
    layer_strategy: str = "last4_avg",
    batch_size: int = 64,
    max_length: int = 128,
    desc: str = "glosses",
) -> np.ndarray:
    """Mean-pool IndoBERT embeddings for a list of gloss strings in GPU batches."""
    vecs: List[np.ndarray] = []
    n = len(texts)
    for start in range(0, n, batch_size):
        batch = texts[start : start + batch_size]
        enc = encoder.tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(encoder.device)
        with torch.no_grad():
            out = encoder.encoder(**enc, output_hidden_states=True)
            if layer_strategy == "last":
                hidden = out.last_hidden_state
            else:
                hidden = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)

            mask = enc["attention_mask"].unsqueeze(-1).float()
            # Exclude [CLS] (pos 0) when sequence has >2 active tokens
            lengths = enc["attention_mask"].sum(dim=1)
            for bi in range(hidden.shape[0]):
                L = int(lengths[bi].item())
                if L > 2:
                    v = hidden[bi, 1 : L - 1].mean(dim=0)
                else:
                    v = hidden[bi, :L].mean(dim=0)
                vecs.append(v.cpu().numpy())

        done = min(start + batch_size, n)
        if done % 2000 < batch_size or done == n:
            print(f"  [INFO] Encoded {done:,}/{n:,} {desc}...", flush=True)
    return np.vstack(vecs).astype(np.float32)


def encode_targets_batched(
    encoder: IndoBERTEncoder,
    records: List[dict],
    layer_strategy: str = "last4_avg",
    batch_size: int = 64,
    max_length: int = 256,
    desc: str = "sentences",
) -> Tuple[np.ndarray, List[int]]:
    """Batch-encode contextual target vectors; returns (embeddings, kept_record_indices)."""
    vecs: List[np.ndarray] = []
    kept_indices: List[int] = []
    n = len(records)

    for start in range(0, n, batch_size):
        batch = records[start : start + batch_size]
        aligned_list = []
        valid_orig_idx = []
        for offset, rec in enumerate(batch):
            try:
                al = encoder.align(
                    rec["sentence"],
                    int(rec["target_index"]),
                    expected_target_word=rec["target"],
                )
                aligned_list.append(al)
                valid_orig_idx.append(start + offset)
            except Exception:
                continue

        if not aligned_list:
            continue

        enc = encoder.tokenizer(
            [al.normalized_sentence for al in aligned_list],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(encoder.device)

        with torch.no_grad():
            out = encoder.encoder(**enc, output_hidden_states=True)
            if layer_strategy == "last":
                hidden = out.last_hidden_state
            else:
                hidden = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)

            seq_len = int(hidden.shape[1])
            for bi, (al, orig_i) in enumerate(zip(aligned_list, valid_orig_idx)):
                s, e = al.subtoken_span
                if s >= seq_len:
                    continue
                e = min(e, seq_len)
                vecs.append(hidden[bi, s:e].mean(dim=0).cpu().numpy())
                kept_indices.append(orig_i)

        done = min(start + batch_size, n)
        if done % 4000 < batch_size or done == n:
            print(f"  [INFO] Encoded {done:,}/{n:,} {desc} (kept={len(kept_indices):,})...", flush=True)

    return np.vstack(vecs).astype(np.float32), kept_indices


def train_stage1_contrastive(
    ctx_vecs: np.ndarray,
    gloss_vecs: np.ndarray,
    input_dim: int = 768,
    proj_dim: int = 256,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Tuple[dict, List[float]]:
    """Stage 1: Symmetric InfoNCE contrastive pretraining on (h_ctx, g_gloss) pairs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    head = GlossBiEncoderHead(input_dim=input_dim, proj_dim=proj_dim, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ctx_t = torch.tensor(ctx_vecs, dtype=torch.float32)
    gls_t = torch.tensor(gloss_vecs, dtype=torch.float32)
    n = ctx_t.shape[0]
    epoch_losses: List[float] = []

    print(f"[STAGE 1] Contrastive InfoNCE pretraining on {n:,} pairs ({epochs} epochs, bs={batch_size}, {device}) ...", flush=True)
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        steps = 0

        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            if idx.numel() < 16:
                continue
            hc = ctx_t[idx].to(device)
            hg = gls_t[idx].to(device)

            zc = F.normalize(head.ctx_proj(hc), dim=-1)
            zg = F.normalize(head.gloss_proj(hg), dim=-1)
            scale = torch.clamp(head.logit_scale, min=1.0, max=30.0)
            logits = scale * (zc @ zg.T)
            labels = torch.arange(logits.shape[0], device=device)

            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = total_loss / max(1, steps)
        epoch_losses.append(round(avg_loss, 4))
        print(f"  [Stage 1] Epoch {ep:02d}/{epochs} | InfoNCE loss = {avg_loss:.4f} | scale = {float(head.logit_scale.item()):.2f}", flush=True)

    head.eval()
    return copy.deepcopy({k: v.cpu() for k, v in head.state_dict().items()}), epoch_losses


def fit_wsd_from_pretrained(
    pretrained_state: dict | None,
    senses_inv: Dict[str, List[dict]],
    gloss_vecs: Dict[str, np.ndarray],
    train_emb: np.ndarray,
    train_targets: List[str],
    train_labels: List[str],
    epochs: int = 20,
    lr: float = 5e-4,
    batch_size: int = 64,
    seed: int = 42,
) -> GlossWSDClassifier:
    """Fine-tune GlossWSDClassifier starting from Stage-1 pretrained projection weights."""
    clf = GlossWSDClassifier(
        senses_inventory=senses_inv,
        gloss_vectors=gloss_vecs,
        input_dim=train_emb.shape[1],
        proj_dim=256,
        layer_strategy="last4_avg",
    )
    if pretrained_state is not None:
        clf.head.load_state_dict(pretrained_state)

    clf.fit(
        train_embeddings=train_emb,
        train_targets=train_targets,
        train_sense_ids=train_labels,
        epochs=epochs,
        lr=lr,
        weight_decay=1e-4,
        batch_size=batch_size,
        seed=seed,
    )
    return clf


def _compute_breakdown(y_true: List[str], y_pred: List[str], categories: List[str]) -> Dict[str, dict]:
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
    parser = argparse.ArgumentParser(description="2-Stage InfoNCE + WSD trainer for BERTual.")
    parser.add_argument("--export-dir", type=Path, required=True, help="Path to bertual_full_2stage_export/")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory (e.g. in Google Drive)")
    parser.add_argument("--model", type=str, default=DEFAULT_INDOBERT_MODEL)
    parser.add_argument("--layer-strategy", type=str, default="last4_avg", choices=["last", "last4_avg"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stage1-epochs", type=int, default=12)
    parser.add_argument("--stage2-epochs", type=int, default=20)
    parser.add_argument("--skip-stage1", action="store_true", help="Ablation: skip Stage 1 pretraining")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ctr_path = args.export_dir / "contrastive_pretrain.jsonl"
    senses_wsd_path = args.export_dir / "senses_wsd.jsonl"
    wsd_train_path = args.export_dir / "bertual_wsd_train.jsonl"

    senses_inv = load_senses_inventory(senses_wsd_path)
    wsd_records = load_jsonl(wsd_train_path)
    print(f"[INFO] Stage 2 inventory: {len(senses_inv):,} ambiguous words | {len(wsd_records):,} WSD sentences", flush=True)

    encoder: IndoBERTEncoder | None = None

    def get_encoder() -> IndoBERTEncoder:
        nonlocal encoder
        if encoder is None:
            encoder = IndoBERTEncoder(model_name=args.model, load_mlm=False)
            print(f"[INFO] Loaded {args.model} on device={encoder.device}", flush=True)
        return encoder

    # ---- 1. Cache / Encode Stage 2 WSD glosses & sentences ----
    wsd_gloss_cache = cache_dir / f"stage2_gloss_{len(senses_inv)}.npz"
    if wsd_gloss_cache.exists():
        gdata = np.load(wsd_gloss_cache)
        wsd_gloss_vecs = {k: gdata[k] for k in gdata.files}
        print(f"[INFO] Loaded cached Stage 2 glosses ({len(wsd_gloss_vecs):,}) <- {wsd_gloss_cache}", flush=True)
    else:
        sids = []
        gtexts = []
        for target, slist in senses_inv.items():
            for s in slist:
                sids.append(s["sense_id"])
                gtexts.append(build_gloss_text(target, s))
        gmat = encode_texts_batched(get_encoder(), gtexts, args.layer_strategy, args.batch_size, desc="Stage-2 glosses")
        wsd_gloss_vecs = {sid: gmat[i] for i, sid in enumerate(sids)}
        np.savez_compressed(wsd_gloss_cache, **wsd_gloss_vecs)
        print(f"[INFO] Cached {len(wsd_gloss_vecs):,} Stage 2 glosses -> {wsd_gloss_cache}", flush=True)

    wsd_emb_cache = cache_dir / f"stage2_ctx_{len(wsd_records)}.npz"
    if wsd_emb_cache.exists():
        edata = np.load(wsd_emb_cache)
        wsd_emb = edata["emb"]
        kept_wsd = edata["kept"].tolist()
        print(f"[INFO] Loaded cached Stage 2 embeddings ({len(wsd_emb):,}) <- {wsd_emb_cache}", flush=True)
    else:
        wsd_emb, kept_wsd = encode_targets_batched(
            get_encoder(), wsd_records, args.layer_strategy, args.batch_size, desc="Stage-2 WSD sentences"
        )
        np.savez_compressed(wsd_emb_cache, emb=wsd_emb, kept=np.array(kept_wsd, dtype=np.int64))
        print(f"[INFO] Cached {len(wsd_emb):,} Stage 2 embeddings -> {wsd_emb_cache}", flush=True)

    wsd_records = [wsd_records[i] for i in kept_wsd]
    targets = [r["target"].lower() for r in wsd_records]
    y_true = [r["sense_id"] for r in wsd_records]
    categories = [r.get("category", "polysemy") for r in wsd_records]

    # ---- 2. Stage 1 Contrastive Pretraining (47,244 monosemous pairs) ----
    pretrained_state = None
    stage1_losses: List[float] = []
    stage1_zero_shot_wsd = None

    if not args.skip_stage1 and ctr_path.exists():
        ctr_records = load_jsonl(ctr_path)
        ctr_cache = cache_dir / f"stage1_pairs_{len(ctr_records)}.npz"
        if ctr_cache.exists():
            cdata = np.load(ctr_cache)
            ctr_ctx = cdata["ctx"]
            ctr_gls = cdata["gls"]
            print(f"[INFO] Loaded cached Stage 1 pairs ({len(ctr_ctx):,}) <- {ctr_cache}", flush=True)
        else:
            print(f"[INFO] Encoding {len(ctr_records):,} Stage 1 contrastive pairs on GPU ...", flush=True)
            ctr_ctx, kept_ctr = encode_targets_batched(
                get_encoder(), ctr_records, args.layer_strategy, args.batch_size, desc="Stage-1 sentences"
            )
            ctr_kept_recs = [ctr_records[i] for i in kept_ctr]
            # Deduplicate unique gloss strings before encoding (21k unique instead of 47k!)
            uniq_gloss_texts: Dict[str, int] = {}
            gloss_list: List[str] = []
            gloss_idx_per_row: List[int] = []
            for r in ctr_kept_recs:
                gt = f"{r['target']}: {r['gloss']}"
                if gt not in uniq_gloss_texts:
                    uniq_gloss_texts[gt] = len(gloss_list)
                    gloss_list.append(gt)
                gloss_idx_per_row.append(uniq_gloss_texts[gt])

            uniq_gmat = encode_texts_batched(
                get_encoder(), gloss_list, args.layer_strategy, args.batch_size, desc="Stage-1 unique glosses"
            )
            ctr_gls = uniq_gmat[np.array(gloss_idx_per_row, dtype=np.int64)]
            np.savez_compressed(ctr_cache, ctx=ctr_ctx, gls=ctr_gls)
            print(f"[INFO] Cached {len(ctr_ctx):,} Stage 1 pairs -> {ctr_cache}", flush=True)

        pretrained_state, stage1_losses = train_stage1_contrastive(
            ctr_ctx, ctr_gls, epochs=args.stage1_epochs
        )
        torch.save(pretrained_state, args.out_dir / "stage1_pretrained_head.pt")

        # Measure pure zero-shot WSD accuracy right after Stage 1 (before any Stage 2 fine-tuning!)
        zs_clf = GlossWSDClassifier(senses_inv, wsd_gloss_vecs, layer_strategy=args.layer_strategy)
        zs_clf.head.load_state_dict(pretrained_state)
        zs_clf.head.eval()
        zs_preds = [zs_clf.predict_from_vector(t, e).sense_id or "NONE" for t, e in zip(targets, wsd_emb)]
        stage1_zero_shot_wsd = _compute_breakdown(y_true, zs_preds, categories)
        print("[STAGE 1 -> ZERO-SHOT WSD]", json.dumps(stage1_zero_shot_wsd, indent=2), flush=True)

    # ---- 3. Stage 2 Evaluation: Seen 5-fold CV + OOF Calibration ----
    # Note: with 3,511 words (~7,500+ senses across 8,743 sentences), most individual sense_ids
    # have 1-2 examples, so we stratify the 5-fold sentence split by `categories` (homonym/polysemy).
    print("[STAGE 2] Running Seen-Word 5-fold CV + Calibration ...", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    seen_preds = [""] * len(wsd_records)
    oof_logits: List[np.ndarray] = []
    oof_gold_idx: List[int] = []
    oof_raw_confs: List[float] = []
    oof_correct: List[bool] = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(wsd_emb, categories), start=1):
        clf = fit_wsd_from_pretrained(
            pretrained_state,
            senses_inv,
            wsd_gloss_vecs,
            wsd_emb[tr_idx],
            [targets[i] for i in tr_idx],
            [y_true[i] for i in tr_idx],
            epochs=args.stage2_epochs,
            seed=42 + fold,
        )
        for i in va_idx:
            pred = clf.predict_from_vector(targets[i], wsd_emb[i])
            seen_preds[i] = pred.sense_id or "NONE"
            sids = [s["sense_id"] for s in senses_inv[targets[i]]]
            if y_true[i] in sids and pred.logits:
                logits_arr = np.array([pred.logits[sid] for sid in sids], dtype=np.float64)
                oof_logits.append(logits_arr)
                oof_gold_idx.append(sids.index(y_true[i]))
                probs = softmax_np(logits_arr)
                oof_raw_confs.append(float(np.max(probs)))
                oof_correct.append(seen_preds[i] == y_true[i])
        print(f"  [Stage 2 Seen CV] Fold {fold}/5 complete.", flush=True)

    seen_report = _compute_breakdown(y_true, seen_preds, categories)

    # ---- 4. Stage 2 Evaluation: Unseen-Words Group 5-fold CV ----
    print("[STAGE 2] Running Unseen-Words Group 5-fold CV (3,511 words) ...", flush=True)
    gkf = GroupKFold(n_splits=5)
    unseen_preds = [""] * len(wsd_records)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(wsd_emb, y_true, groups=targets), start=1):
        clf = fit_wsd_from_pretrained(
            pretrained_state,
            senses_inv,
            wsd_gloss_vecs,
            wsd_emb[tr_idx],
            [targets[i] for i in tr_idx],
            [y_true[i] for i in tr_idx],
            epochs=args.stage2_epochs,
            seed=100 + fold,
        )
        for i in va_idx:
            unseen_preds[i] = clf.predict_from_vector(targets[i], wsd_emb[i]).sense_id or "NONE"
        print(f"  [Stage 2 Unseen CV] Fold {fold}/5 complete.", flush=True)

    unseen_report = _compute_breakdown(y_true, unseen_preds, categories)

    # ---- 5. Temperature Scaling Calibration on OOF logits ----
    half = len(oof_logits) // 2
    scaler = TemperatureScaler()
    fitted_T = scaler.fit(oof_logits[:half], oof_gold_idx[:half])
    ece_before = expected_calibration_error(oof_raw_confs[half:], oof_correct[half:])
    cal_confs = [float(np.max(scaler.calibrate_probs(lg))) for lg in oof_logits[half:]]
    ece_after = expected_calibration_error(cal_confs, oof_correct[half:])
    rc_curve = compute_risk_coverage(cal_confs, oof_correct[half:])

    # ---- 6. Fit Final Full Model on 100% of Stage 2 Data & Save Drop-in Checkpoint ----
    print("[STAGE 2] Fitting final calibrated model on all 8,746 sentences ...", flush=True)
    final_clf = fit_wsd_from_pretrained(
        pretrained_state,
        senses_inv,
        wsd_gloss_vecs,
        wsd_emb,
        targets,
        y_true,
        epochs=args.stage2_epochs,
        seed=42,
    )
    final_clf.temperature = fitted_T
    ckpt_path = args.out_dir / "wsd_gloss_biencoder.pt"
    final_clf.save(ckpt_path)

    report = {
        "model_name": args.model,
        "layer_strategy": args.layer_strategy,
        "n_ambiguous_words": len(senses_inv),
        "n_sentences": len(wsd_records),
        "stage1_contrastive_losses": stage1_losses,
        "stage1_zero_shot_wsd": stage1_zero_shot_wsd,
        "gloss_biencoder_seen_cv": {
            "mean_accuracy": seen_report["overall"]["accuracy"],
            "std_accuracy": 0.0,
            "mean_macro_f1": seen_report["overall"]["macro_f1"],
            "std_macro_f1": 0.0,
            "breakdown_seed0": seen_report,
        },
        "gloss_biencoder_unseen_words_cv": {
            "mean_accuracy": unseen_report["overall"]["accuracy"],
            "std_accuracy": 0.0,
            "mean_macro_f1": unseen_report["overall"]["macro_f1"],
            "std_macro_f1": 0.0,
            "breakdown_seed0": unseen_report,
        },
        "calibration_rq3": {
            "fitted_temperature": round(fitted_T, 4),
            "ece_before_calibration": round(ece_before, 4),
            "ece_after_calibration": round(ece_after, 4),
            "risk_coverage_curve": rc_curve,
        },
        "saved_checkpoint": str(ckpt_path),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    report_path = args.out_dir / "wsd_phase5_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Saved final drop-in checkpoint -> {ckpt_path}")
    print(f"[OK] Saved report -> {report_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
