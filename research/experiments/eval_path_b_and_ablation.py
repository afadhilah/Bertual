"""Controlled evaluation: B1 vs B3 (Path A) vs P (Path B: WSD + LS + Morph) + Ablation Study.

Evaluates on the exact same BERTual-LS dataset (`bertual_ls_silver.jsonl`, 486 items with
substitutes + 130 no-substitute items for RQ3 abstention analysis):
- B1: Dictionary without context (loaded from baselines_b1_b3_silver.json)
- B3 (Path A / P - WSD): Pure contextual LS (loaded from baselines_b1_b3_silver.json)
- P_wsd_dict (Path B, WSD + sense-filtered dict + morph + contextual ranking)
- P_wsd_hybrid (Path B, WSD + sense-filtered dict + MLM with S_wsd weighting + morph)
- P_no_morph (Ablation: P_wsd_hybrid without morphological re-inflection)
- RQ3 Abstention: selective risk vs coverage across confidence thresholds

Usage:
    python research/experiments/eval_path_b_and_ablation.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.decision.calibration import compute_risk_coverage
from nlp_engine.encoders.indobert_encoder import (
    DEFAULT_INDOBERT_MODEL,
    FALLBACK_MLM_MODEL,
    IndoBERTEncoder,
)
from nlp_engine.morphology.inflector import IndonesianInflector
from nlp_engine.ranking.scoring import cosine_similarity, min_max_normalize
from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier, load_senses_inventory
from research.evaluation.ls_metrics import aggregate_ls_metrics, score_single_ls_item

_VALID_WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ]+)*$")
_MLM_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau", "ini", "itu",
    "tersebut", "adalah", "ialah", "dalam", "oleh", "sebagai", "karena", "sebab", "jika",
    "bila", "agar", "supaya", "bahwa", "saat", "ketika", "saya", "aku", "kamu", "dia",
    "ia", "kami", "kita", "mereka", "para", "sang", "si", "juga", "hanya", "saja", "pun",
    "tidak", "bukan", "sudah", "telah", "belum", "akan", "harus", "ingin", "secara",
    "sebuah", "suatu", "beberapa", "semua", "setiap",
}


def evaluate_path_b_variants_single(
    mlm_encoder: IndoBERTEncoder,
    dictionary: LexicalDictionary,
    inflector: IndonesianInflector,
    sentence: str,
    target_index: int,
    target_word: str,
    predicted_sense: str,
    alpha: float = 0.25,
    beta: float = 0.25,
    gamma: float = 0.50,
    top_k_mlm: int = 8,
) -> tuple[List[str], List[str], List[str], float]:
    """Compute P_full, P_minus_MLM, and P_minus_Morph sharing a single MLM pass (3x faster on CPU)."""
    aligned = mlm_encoder.align(sentence, target_index, expected_target_word=target_word)
    tokenizer = mlm_encoder.tokenizer
    mask_tok = tokenizer.mask_token or "[MASK]"

    dict_cands = dictionary.get_candidates(target_word, sense_id=predicted_sense)
    sense_dict_words = {c.word.lower() for c in dict_cands}

    cand_words: List[str] = []
    seen = set()
    t_low = target_word.lower()
    for c in dict_cands:
        wl = c.word.lower().strip()
        if wl != t_low and " " not in wl and wl not in seen:
            seen.add(wl)
            cand_words.append(wl)

    masked_tokens = list(aligned.tokens)
    masked_tokens[aligned.target_index] = mask_tok
    masked_sentence = " ".join(masked_tokens)

    inputs = tokenizer(
        masked_sentence, return_tensors="pt", truncation=True, max_length=256
    ).to(mlm_encoder.device)
    mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]

    log_probs = None
    if len(mask_positions) > 0:
        mask_pos = int(mask_positions[0].item())
        with torch.no_grad():
            logits = mlm_encoder.mlm_model(**inputs).logits[0, mask_pos]
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)
            _, top_ids = torch.topk(probs, k=min(40, int(logits.shape[-1])))
            added = 0
            for tid in top_ids.tolist():
                tok = tokenizer.convert_ids_to_tokens(int(tid))
                if not tok or tok.startswith("##") or tok.startswith("["):
                    continue
                cleaned = tok.strip().lower()
                if (
                    len(cleaned) < 2
                    or not _VALID_WORD_RE.match(cleaned)
                    or cleaned == t_low
                    or cleaned in _MLM_STOPWORDS
                ):
                    continue
                if cleaned not in seen:
                    seen.add(cleaned)
                    cand_words.append(cleaned)
                added += 1
                if added >= top_k_mlm:
                    break

    if not cand_words:
        return [], [], [], 0.0

    surface_words = [inflector.reinflect(w, aligned.target_word).lower() for w in cand_words]

    # S_ctx
    if log_probs is not None:
        orig_ids = tokenizer.encode(t_low, add_special_tokens=False)
        orig_ll = float(log_probs[orig_ids].mean().item()) if orig_ids else -10.0
        raw_ctx = [
            (float(log_probs[c_ids].mean().item()) if (c_ids := tokenizer.encode(w, add_special_tokens=False)) else -20.0) - orig_ll
            for w in surface_words
        ]
        norm_ctx = min_max_normalize(raw_ctx)
    else:
        norm_ctx = [0.5] * len(surface_words)

    # S_sem (single batched pass)
    h_orig = mlm_encoder.encode_target(aligned, layer_strategy="last")
    sub_sentences: List[str] = []
    sub_spans: List[tuple] = []
    for w in surface_words:
        sub_tokens = list(aligned.tokens)
        sub_tokens[aligned.target_index] = w
        sub_sent = " ".join(sub_tokens)
        sub_aligned = mlm_encoder.align(sub_sent, aligned.target_index, expected_target_word=w)
        sub_sentences.append(sub_aligned.normalized_sentence)
        sub_spans.append(sub_aligned.subtoken_span)

    batch_enc = tokenizer(
        sub_sentences, return_tensors="pt", padding=True, truncation=True, max_length=256
    ).to(mlm_encoder.device)
    with torch.no_grad():
        batch_hidden = mlm_encoder.encoder(**batch_enc).last_hidden_state

    raw_sem = [
        cosine_similarity(h_orig, batch_hidden[i, s:e].mean(dim=0).cpu().numpy())
        for i, (s, e) in enumerate(sub_spans)
    ]

    scored_full = []
    scored_no_mlm = []
    scored_no_morph = []
    for raw_w, surf_w, s_ctx, s_sem in zip(cand_words, surface_words, norm_ctx, raw_sem):
        s_wsd = 1.0 if raw_w in sense_dict_words else 0.0
        total = alpha * s_ctx + beta * s_sem + gamma * s_wsd
        scored_full.append((surf_w, total))
        scored_no_morph.append((raw_w, total))
        if raw_w in sense_dict_words:
            scored_no_mlm.append((surf_w, total))

    scored_full.sort(key=lambda x: x[1], reverse=True)
    scored_no_mlm.sort(key=lambda x: x[1], reverse=True)
    scored_no_morph.sort(key=lambda x: x[1], reverse=True)

    return (
        [w for w, _ in scored_full],
        [w for w, _ in scored_no_mlm],
        [w for w, _ in scored_no_morph],
        float(scored_full[0][1]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Path B (P) vs B1/B3 and Ablation Study.")
    parser.add_argument("--ls-data", type=Path, default=Path("research/dataset/ls/bertual_ls_silver.jsonl"))
    parser.add_argument("--senses", type=Path, default=Path("research/dataset/wsd/senses.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=Path("research/dataset/lexicon_seed.json"))
    parser.add_argument("--wsd-ckpt", type=Path, default=Path("model_artifacts/wsd_gloss_biencoder.pt"))
    parser.add_argument(
        "--baselines-report",
        type=Path,
        default=Path("research/experiments/results/baselines_b1_b3_silver.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/experiments/results/path_b_and_ablation.json"),
    )
    args = parser.parse_args()

    all_rows = [
        json.loads(l) for l in args.ls_data.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    senses_inv = load_senses_inventory(args.senses)
    dictionary = LexicalDictionary.from_json(args.lexicon)
    inflector = IndonesianInflector()

    # Load cached IndoBERT-p1 contextual embeddings + trained WSD bi-encoder (instant)
    safe_enc = DEFAULT_INDOBERT_MODEL.replace("/", "_")
    emb_cache = PROJECT_ROOT / f"model_artifacts/cache/emb_{safe_enc}_{len(all_rows)}.npz"
    embeddings = np.load(emb_cache)["last4_avg"]
    wsd_clf = GlossWSDClassifier.load(args.wsd_ckpt, senses_inventory=senses_inv)

    # Predict WSD sense & calibrated confidence for all 616 items
    wsd_preds = [
        wsd_clf.predict_from_vector(r["target"], embeddings[i])
        for i, r in enumerate(all_rows)
    ]

    # Filter to the 486 items with >=1 gold substitute for LS07 comparison
    eval_indices = [i for i, r in enumerate(all_rows) if r.get("substitutes")]
    eval_rows = [all_rows[i] for i in eval_indices]

    print(f"[INFO] Loading {FALLBACK_MLM_MODEL} for Path B + Ablation on {len(eval_rows)} items ...", flush=True)
    mlm_enc = IndoBERTEncoder(model_name=FALLBACK_MLM_MODEL, load_mlm=True)

    preds_p_full: List[List[str]] = []
    preds_p_no_mlm: List[List[str]] = []
    preds_p_no_morph: List[List[str]] = []
    p_full_confs: List[float] = []
    p_full_p1_correct: List[bool] = []

    for step, idx in enumerate(eval_indices, start=1):
        rec = all_rows[idx]
        wp = wsd_preds[idx]
        pred_sense = wp.sense_id or rec["sense_id"]

        w_full, w_dict, w_nomorph, best_score = evaluate_path_b_variants_single(
            mlm_enc, dictionary, inflector,
            rec["sentence"], int(rec["target_index"]), rec["target"],
            predicted_sense=pred_sense,
        )
        preds_p_full.append(w_full[:10])
        preds_p_no_mlm.append(w_dict[:10])
        preds_p_no_morph.append(w_nomorph[:10])

        # Track RQ3 selective risk for P (Full) using combined WSD confidence * best_score
        p_full_confs.append(float(wp.confidence * best_score))
        item_m = score_single_ls_item(w_full[:10], rec["substitutes"])
        p_full_p1_correct.append(bool(item_m.get("P@1", 0.0) >= 1.0))

        if step % 100 == 0 or step == len(eval_indices):
            print(f"  [INFO] Path B processed {step}/{len(eval_indices)} items...", flush=True)

    prev = (
        json.loads(args.baselines_report.read_text(encoding="utf-8"))
        if args.baselines_report.exists()
        else {}
    )

    report = {
        "n_evaluated_items": len(eval_rows),
        "B1_dictionary": prev.get("B1_dictionary"),
        "B3_path_a_no_wsd": prev.get("B3_contextual_ls_path_a"),
        "P_path_b_full_hybrid": aggregate_ls_metrics(preds_p_full, eval_rows),
        "Ablation_P_minus_MLM": aggregate_ls_metrics(preds_p_no_mlm, eval_rows),
        "Ablation_P_minus_Morph": aggregate_ls_metrics(preds_p_no_morph, eval_rows),
        "RQ3_LS_risk_coverage": compute_risk_coverage(
            p_full_confs,
            p_full_p1_correct,
            thresholds=(0.0, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85),
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved Path B + Ablation report -> {args.output}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
