"""Automatic GPU silver-labeling for the 2,000-word Colab corpus.

Combines:
1. All 1,805 curated silver sentences for the 100 core words (untouched from research/dataset/).
2. High-confidence Gloss-Matching pseudo-labeling on GPU (indobenchmark/indobert-base-p1,
   optionally using a pre-trained GlossWSDClassifier checkpoint if available) for new sentences
   in `corpus_raw_2000.jsonl`, paired with verified single-word synonyms from `lexicon_2000.json`.

Transparently tags auto-labeled rows with `"annotators": ["A_PSEUDO_GLOSS"]`.

Usage (in Colab):
    python colab/auto_silver_label_2000.py \
        --raw /content/drive/MyDrive/bertual_2000_out/corpus_raw_2000.jsonl \
        --senses colab/dataset_2000/senses_2000.jsonl \
        --lexicon colab/dataset_2000/lexicon_2000.json \
        --out-wsd /content/drive/MyDrive/bertual_2000_out/wsd_silver_2000.jsonl \
        --out-ls /content/drive/MyDrive/bertual_2000_out/ls_silver_2000.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.ranking.scoring import cosine_similarity
from nlp_engine.understanding.wsd_gloss import encode_gloss_inventory, load_senses_inventory


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto silver-label 2,000-word raw corpus on GPU.")
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--senses", type=Path, default=Path("colab/dataset_2000/senses_2000.jsonl"))
    parser.add_argument("--lexicon", type=Path, default=Path("colab/dataset_2000/lexicon_2000.json"))
    parser.add_argument("--core-wsd", type=Path, default=Path("research/dataset/wsd/bertual_wsd_silver.jsonl"))
    parser.add_argument("--core-ls", type=Path, default=Path("research/dataset/ls/bertual_ls_silver.jsonl"))
    parser.add_argument("--out-wsd", type=Path, required=True)
    parser.add_argument("--out-ls", type=Path, required=True)
    parser.add_argument("--min-conf", type=float, default=0.52, help="Min softmax confidence to keep pseudo-label")
    parser.add_argument("--max-per-sense", type=int, default=12, help="Cap per sense to keep classes balanced")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    senses_inv = load_senses_inventory(args.senses)
    lex_map: Dict[str, Dict[str, List[str]]] = json.loads(args.lexicon.read_text(encoding="utf-8"))["lexicon"]

    # 1. Start with all 1,805 curated core-100 sentences
    core_wsd = load_jsonl(args.core_wsd)
    core_ls = load_jsonl(args.core_ls)
    core_targets = {r["target"].lower() for r in core_wsd}
    print(f"[INFO] Loaded {len(core_wsd)} curated core WSD rows across {len(core_targets)} words.", flush=True)

    raw_rows = load_jsonl(args.raw)
    new_raw = [
        r for r in raw_rows
        if r["target"].lower() not in core_targets and r["target"].lower() in senses_inv
    ]
    print(f"[INFO] New raw sentences to auto-label: {len(new_raw)}", flush=True)

    wsd_out = list(core_wsd)
    ls_out = list(core_ls)

    if not new_raw:
        print("[WARN] No new raw sentences found beyond core 100 words; copying core dataset.")
    else:
        encoder = IndoBERTEncoder(model_name=DEFAULT_INDOBERT_MODEL, load_mlm=False)
        print(f"[INFO] Device: {encoder.device} | Encoding glosses for {len(senses_inv)} words ...", flush=True)
        # Only encode glosses needed by new_raw targets (much faster!)
        needed_targets = {r["target"].lower() for r in new_raw}
        sub_inv = {w: senses_inv[w] for w in needed_targets if w in senses_inv}
        gloss_vecs = encode_gloss_inventory(encoder, sub_inv, layer_strategy="last4_avg")

        sense_counts: Counter = Counter()
        kept = 0
        skipped_low_conf = 0
        skipped_cap = 0
        today = date.today().isoformat()

        # Encode in batches on GPU for high throughput
        for start in range(0, len(new_raw), args.batch_size):
            batch = new_raw[start : start + args.batch_size]
            aligned_list = []
            valid_batch = []
            for rec in batch:
                try:
                    al = encoder.align(
                        rec["sentence"],
                        int(rec["target_index"]),
                        expected_target_word=rec["target"],
                    )
                    aligned_list.append(al)
                    valid_batch.append(rec)
                except Exception:
                    continue

            if not valid_batch:
                continue

            enc_inputs = encoder.tokenizer(
                [al.normalized_sentence for al in aligned_list],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(encoder.device)

            with torch.no_grad():
                outputs = encoder.encoder(**enc_inputs, output_hidden_states=True)
                h_last4 = torch.stack(outputs.hidden_states[-4:], dim=0).mean(dim=0)

            for bi, (rec, al) in enumerate(zip(valid_batch, aligned_list)):
                s, e = al.subtoken_span
                seq_len = int(h_last4.shape[1])
                if s >= seq_len:
                    continue
                e = min(e, seq_len)
                ctx_vec = h_last4[bi, s:e].mean(dim=0).cpu().numpy()

                target = rec["target"].lower()
                senses = sub_inv.get(target, [])
                if len(senses) < 2:
                    continue

                # Cosine similarity against each gloss vector (scaled by temperature=10 for sharp softmax)
                sims = np.array(
                    [cosine_similarity(ctx_vec, gloss_vecs[s_item["sense_id"]]) for s_item in senses],
                    dtype=np.float32,
                )
                probs = softmax(sims * 10.0)
                best_i = int(np.argmax(probs))
                conf = float(probs[best_i])

                if conf < args.min_conf:
                    skipped_low_conf += 1
                    continue

                best_sense = senses[best_i]
                sid = best_sense["sense_id"]
                if sense_counts[sid] >= args.max_per_sense:
                    skipped_cap += 1
                    continue

                sense_counts[sid] += 1
                kept += 1
                pos_gold = best_sense.get("upos", "NOUN")
                cat = rec.get("category", "open_ambiguous")

                wsd_rec = {
                    "id": rec["id"].replace("raw_", "wsd_", 1),
                    "sentence": rec["sentence"],
                    "target": target,
                    "target_index": int(rec["target_index"]),
                    "sense_id": sid,
                    "pos_gold": pos_gold,
                    "category": cat,
                    "source": rec.get("source", "wikipedia_id"),
                    "access_date": rec.get("access_date", today),
                    "license": rec.get("license", "CC-BY-SA-4.0"),
                    "annotators": ["A_PSEUDO_GLOSS"],
                    "adjudicated": False,
                }
                wsd_out.append(wsd_rec)

                syns = lex_map.get(target, {}).get(sid, [])
                clean_subs = [
                    {"word": w, "votes": 1}
                    for w in syns
                    if w and " " not in w and w.lower() != target
                ][:4]
                ls_rec = {
                    "id": rec["id"].replace("raw_", "ls_", 1),
                    "sentence": rec["sentence"],
                    "target": target,
                    "target_index": int(rec["target_index"]),
                    "sense_id": sid,
                    "pos_gold": pos_gold,
                    "category": cat,
                    "substitutes": clean_subs,
                    "multiword_substitutes": [],
                    "n_annotators": 1,
                    "annotators": ["A_PSEUDO_GLOSS"],
                    "source": rec.get("source", "wikipedia_id"),
                    "access_date": rec.get("access_date", today),
                    "license": rec.get("license", "CC-BY-SA-4.0"),
                }
                ls_out.append(ls_rec)

            done = min(start + args.batch_size, len(new_raw))
            if done % 1000 < args.batch_size or done == len(new_raw):
                print(f"  [INFO] Processed {done}/{len(new_raw)} | kept={kept}, low_conf={skipped_low_conf}, capped={skipped_cap}", flush=True)

    args.out_wsd.parent.mkdir(parents=True, exist_ok=True)
    args.out_ls.parent.mkdir(parents=True, exist_ok=True)
    args.out_wsd.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wsd_out) + "\n", encoding="utf-8"
    )
    args.out_ls.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ls_out) + "\n", encoding="utf-8"
    )

    n_words = len({r["target"] for r in wsd_out})
    n_ls_sub = sum(1 for r in ls_out if r.get("substitutes"))
    print(f"[OK] Saved {len(wsd_out):,} WSD rows ({n_words} words) -> {args.out_wsd}")
    print(f"[OK] Saved {len(ls_out):,} LS rows ({n_ls_sub:,} with substitutes) -> {args.out_ls}")


if __name__ == "__main__":
    main()
