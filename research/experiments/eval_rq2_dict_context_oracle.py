"""Fast RQ2 baselines on 100-word BERTual-LS (1,368 items):
1. Dict + Context (All Senses, No WSD): all-senses dict ranked by 0.5*S_ctx + 0.5*S_sem
2. Oracle-WSD (Gold Sense Dict + Context): gold-sense dict ranked by 0.5*S_ctx + 0.5*S_sem
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.encoders.indobert_encoder import FALLBACK_MLM_MODEL, IndoBERTEncoder
from nlp_engine.morphology.inflector import IndonesianInflector
from nlp_engine.ranking.scoring import cosine_similarity, min_max_normalize
from research.evaluation.ls_metrics import aggregate_ls_metrics

CACHE_DIR = PROJECT_ROOT / "model_artifacts" / "cache"
OUT_JSON = PROJECT_ROOT / "research" / "experiments" / "results" / "rq2_dict_context_and_oracle.json"


def main():
    t0 = time.time()
    g200 = np.load(CACHE_DIR / "gloss_indobenchmark_indobert-base-p1_last4_avg_200.npz")
    words100 = {k.rsplit("_", 1)[0] for k in g200.keys()}

    ls_all = [
        json.loads(l)
        for l in (PROJECT_ROOT / "research/dataset/ls/bertual_ls_silver.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    items = [r for r in ls_all if r["target"] in words100 and r.get("substitutes")]
    print(f"[INFO] Loaded {len(items)} LS items for 100 words.", flush=True)

    dictionary = LexicalDictionary.from_json(PROJECT_ROOT / "research/dataset/lexicon_seed.json")
    inflector = IndonesianInflector()
    mlm_enc = IndoBERTEncoder(model_name=FALLBACK_MLM_MODEL, load_mlm=True)
    tokenizer = mlm_enc.tokenizer
    mask_tok = tokenizer.mask_token or "[MASK]"

    preds_dict_ctx: List[List[str]] = []
    preds_oracle_dict: List[List[str]] = []

    with torch.inference_mode():
        for idx, rec in enumerate(items, 1):
            sent = rec["sentence"]
            t_idx = int(rec["target_index"])
            t_word = rec["target"]
            t_low = t_word.lower()
            gold_sense = rec["sense_id"]

            aligned = mlm_enc.align(sent, t_idx, expected_target_word=t_word)

            all_dict_words: List[str] = []
            seen_all = set()
            for c in dictionary.get_candidates(t_word, sense_id=None):
                wl = c.word.lower().strip()
                if wl != t_low and " " not in wl and wl not in seen_all:
                    seen_all.add(wl)
                    all_dict_words.append(wl)

            gold_dict_words: List[str] = []
            seen_gold = set()
            for c in dictionary.get_candidates(t_word, sense_id=gold_sense):
                wl = c.word.lower().strip()
                if wl != t_low and " " not in wl and wl not in seen_gold:
                    seen_gold.add(wl)
                    gold_dict_words.append(wl)

            union_words = list(dict.fromkeys(all_dict_words + gold_dict_words))
            if not union_words:
                preds_dict_ctx.append([])
                preds_oracle_dict.append([])
                continue

            surface_map = {w: inflector.reinflect(w, aligned.target_word).lower() for w in union_words}

            # Single masked pass for S_ctx
            masked_tokens = list(aligned.tokens)
            masked_tokens[aligned.target_index] = mask_tok
            inputs = tokenizer(
                " ".join(masked_tokens), return_tensors="pt", truncation=True, max_length=128
            ).to(mlm_enc.device)
            mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]

            if len(mask_positions) > 0:
                mask_pos = int(mask_positions[0].item())
                logits = mlm_enc.mlm_model(**inputs).logits[0, mask_pos]
                log_probs = torch.log_softmax(logits, dim=-1)
                orig_ids = tokenizer.encode(t_low, add_special_tokens=False)
                orig_ll = float(log_probs[orig_ids].mean().item()) if orig_ids else -10.0
                raw_ctx_map = {}
                for w in union_words:
                    c_ids = tokenizer.encode(surface_map[w], add_special_tokens=False)
                    raw_ctx_map[w] = (float(log_probs[c_ids].mean().item()) if c_ids else -20.0) - orig_ll
            else:
                raw_ctx_map = {w: 0.0 for w in union_words}

            # Single batched encoder pass for h_orig + all candidate substitutions
            sub_sents = [aligned.normalized_sentence]
            sub_spans = [aligned.subtoken_span]
            for w in union_words:
                sw = surface_map[w]
                sub_toks = list(aligned.tokens)
                sub_toks[aligned.target_index] = sw
                sub_al = mlm_enc.align(" ".join(sub_toks), aligned.target_index, expected_target_word=sw)
                sub_sents.append(sub_al.normalized_sentence)
                sub_spans.append(sub_al.subtoken_span)

            batch_enc = tokenizer(
                sub_sents, return_tensors="pt", padding=True, truncation=True, max_length=128
            ).to(mlm_enc.device)
            batch_hidden = mlm_enc.encoder(**batch_enc).last_hidden_state
            s0, e0 = sub_spans[0]
            h_orig = batch_hidden[0, s0:e0].mean(dim=0).cpu().numpy()

            raw_sem_map = {
                w: float(cosine_similarity(h_orig, batch_hidden[i + 1, s:e].mean(dim=0).cpu().numpy()))
                for i, (w, (s, e)) in enumerate(zip(union_words, sub_spans[1:]))
            }

            def _rank(pool: List[str]) -> List[str]:
                if not pool:
                    return []
                n_ctx = min_max_normalize([raw_ctx_map[w] for w in pool])
                n_sem = min_max_normalize([raw_sem_map[w] for w in pool])
                scored = [(0.5 * sc + 0.5 * ss, surface_map[w]) for w, sc, ss in zip(pool, n_ctx, n_sem)]
                scored.sort(key=lambda x: x[0], reverse=True)
                return [w for _, w in scored[:10]]

            preds_dict_ctx.append(_rank(all_dict_words))
            preds_oracle_dict.append(_rank(gold_dict_words))

            if idx % 200 == 0 or idx == len(items):
                print(f"  [{idx}/{len(items)}] elapsed={time.time()-t0:.1f}s", flush=True)

    out = {
        "n_items": len(items),
        "Dict_plus_Context_NoWSD": aggregate_ls_metrics(preds_dict_ctx, items),
        "Oracle_WSD_DictContext": aggregate_ls_metrics(preds_oracle_dict, items),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    print(f"[DONE] Saved -> {OUT_JSON} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
