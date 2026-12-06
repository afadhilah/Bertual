"""Fast local evaluation of Baseline B1 (Dictionary) vs B3 (Contextual LS / Path A) on BERTual-LS.

Optimised for local CPU:
- Computes MLM top-K candidates AND masked log-prob `S_ctx` in a SINGLE MLM forward pass per sentence.
- Uses `indolem/indobert-base-uncased` (verified trained MLM head) for B3.

Usage:
    python research/experiments/eval_baselines_local.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Dict, List

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.encoders.indobert_encoder import FALLBACK_MLM_MODEL, IndoBERTEncoder
from nlp_engine.ranking.scoring import cosine_similarity, min_max_normalize
from research.baselines.b1_dictionary import DictionaryBaselineB1
from research.evaluation.ls_metrics import aggregate_ls_metrics

_VALID_WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ]+(?:-[A-Za-zÀ-ÖØ-öø-ÿ]+)*$")


def run_fast_b3_single(
    encoder: IndoBERTEncoder,
    dictionary: LexicalDictionary,
    sentence: str,
    target_index: int,
    target_word: str,
    top_k_mlm: int = 15,
    alpha: float = 0.5,
    beta: float = 0.5,
) -> List[str]:
    """Fast Path A (B3): single masked pass for MLM + S_ctx, batched passes for S_sem."""
    aligned = encoder.align(sentence, target_index, expected_target_word=target_word)
    tokenizer = encoder.tokenizer
    mask_tok = tokenizer.mask_token or "[MASK]"

    masked_tokens = list(aligned.tokens)
    masked_tokens[aligned.target_index] = mask_tok
    masked_sentence = " ".join(masked_tokens)

    inputs = tokenizer(
        masked_sentence, return_tensors="pt", truncation=True, max_length=512
    ).to(encoder.device)
    mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) == 0:
        return [c.word for c in dictionary.get_candidates(target_word)]

    mask_pos = int(mask_positions[0].item())
    with torch.no_grad():
        logits = encoder.mlm_model(**inputs).logits[0, mask_pos]
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        top_probs, top_ids = torch.topk(probs, k=min(60, int(logits.shape[-1])))

    # Collect MLM candidates + dictionary candidates
    cand_words: List[str] = []
    seen = set()
    t_low = target_word.lower()

    for c in dictionary.get_candidates(target_word):
        wl = c.word.lower().strip()
        if wl != t_low and " " not in wl and wl not in seen:
            seen.add(wl)
            cand_words.append(wl)

    mlm_added = 0
    for tid in top_ids.tolist():
        tok = tokenizer.convert_ids_to_tokens(int(tid))
        if not tok or tok.startswith("##") or tok.startswith("["):
            continue
        cleaned = tok.strip().lower()
        if len(cleaned) < 2 or not _VALID_WORD_RE.match(cleaned) or cleaned == t_low:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            cand_words.append(cleaned)
        mlm_added += 1
        if mlm_added >= top_k_mlm:
            break

    if not cand_words:
        return []

    # S_ctx from the single masked log_probs vector
    orig_ids = tokenizer.encode(t_low, add_special_tokens=False)
    orig_ll = float(log_probs[orig_ids].mean().item()) if orig_ids else -10.0

    raw_ctx: List[float] = []
    for w in cand_words:
        c_ids = tokenizer.encode(w, add_special_tokens=False)
        c_ll = float(log_probs[c_ids].mean().item()) if c_ids else -20.0
        raw_ctx.append(c_ll - orig_ll)
    norm_ctx = min_max_normalize(raw_ctx)

    # S_sem: original h_target vs candidate contextual vectors (batched for CPU speed)
    h_orig = encoder.encode_target(aligned, layer_strategy="last")
    sub_sentences: List[str] = []
    sub_spans: List[tuple] = []
    for w in cand_words:
        sub_tokens = list(aligned.tokens)
        sub_tokens[aligned.target_index] = w
        sub_sent = " ".join(sub_tokens)
        sub_aligned = encoder.align(sub_sent, aligned.target_index, expected_target_word=w)
        sub_sentences.append(sub_aligned.normalized_sentence)
        sub_spans.append(sub_aligned.subtoken_span)

    batch_enc = tokenizer(
        sub_sentences,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    ).to(encoder.device)
    with torch.no_grad():
        batch_hidden = encoder.encoder(**batch_enc).last_hidden_state

    raw_sem: List[float] = []
    for row_idx, (s_start, s_end) in enumerate(sub_spans):
        h_cand = batch_hidden[row_idx, s_start:s_end].mean(dim=0).cpu().numpy()
        raw_sem.append(cosine_similarity(h_orig, h_cand))

    scored = [
        (w, alpha * s_ctx + beta * s_sem)
        for w, s_ctx, s_sem in zip(cand_words, norm_ctx, raw_sem)
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [w for w, _ in scored]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Baseline B1 vs B3 on BERTual-LS locally.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("research/dataset/ls/bertual_ls_silver.jsonl"),
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=Path("research/dataset/lexicon_seed.json"),
    )
    parser.add_argument("--mlm-model", type=str, default=FALLBACK_MLM_MODEL)
    parser.add_argument("--max-items", type=int, default=0, help="0 = evaluate all items with >=1 substitute")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/experiments/results/baselines_b1_b3_silver.json"),
    )
    args = parser.parse_args()

    all_rows = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_rows = [r for r in all_rows if r.get("substitutes")]
    if args.max_items > 0:
        eval_rows = eval_rows[: args.max_items]

    dictionary = LexicalDictionary.from_json(args.lexicon)
    b1 = DictionaryBaselineB1(dictionary)

    print(f"[INFO] Evaluating B1 on {len(eval_rows)} items ...", flush=True)
    b1_preds = [[c.word for c in b1.predict(r["target"], top_k=10)] for r in eval_rows]
    b1_metrics = aggregate_ls_metrics(b1_preds, eval_rows)

    print(f"[INFO] Loading {args.mlm_model} for B3 (Path A) on {len(eval_rows)} items ...", flush=True)
    encoder = IndoBERTEncoder(model_name=args.mlm_model, load_mlm=True)
    b3_preds: List[List[str]] = []
    for i, r in enumerate(eval_rows, start=1):
        preds = run_fast_b3_single(
            encoder=encoder,
            dictionary=dictionary,
            sentence=r["sentence"],
            target_index=int(r["target_index"]),
            target_word=r["target"],
        )
        b3_preds.append(preds[:10])
        if i % 50 == 0 or i == len(eval_rows):
            print(f"  [INFO] B3 processed {i}/{len(eval_rows)} items...", flush=True)

    b3_metrics = aggregate_ls_metrics(b3_preds, eval_rows)

    report = {
        "dataset": str(args.data),
        "n_evaluated_items": len(eval_rows),
        "mlm_model": args.mlm_model,
        "B1_dictionary": b1_metrics,
        "B3_contextual_ls_path_a": b3_metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved B1 vs B3 report -> {args.output}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
