"""Restore the 44 classic Indonesian ambiguous words (apel, genting, bunga, cair, virus, etc.)
that were absent from KBBI's 2-example-per-sense filter into:
- research/dataset/wsd/senses.jsonl (3,511 -> 3,555 words)
- research/dataset/lexicon_seed.json
- model_artifacts/wsd_gloss_biencoder.pt (adds 88 gloss vectors without altering trained weights)
"""

from __future__ import annotations

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import json
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.understanding.wsd_gloss import encode_gloss_inventory

SENSES_PATH = PROJECT_ROOT / "research/dataset/wsd/senses.jsonl"
LEXICON_PATH = PROJECT_ROOT / "research/dataset/lexicon_seed.json"
CKPT_PATH = PROJECT_ROOT / "model_artifacts/wsd_gloss_biencoder.pt"
CORE_SENSES_SRC = PROJECT_ROOT / "colab/dataset_2000/senses_2000.jsonl"
CORE_LEX_SRC = PROJECT_ROOT / "colab/dataset_2000/lexicon_2000.json"


def main() -> None:
    cur_rows = [json.loads(l) for l in SENSES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    cur_targets = {r["target"].lower() for r in cur_rows}

    core100_rows = [json.loads(l) for l in CORE_SENSES_SRC.read_text(encoding="utf-8").splitlines() if l.strip()][:100]
    core100_lex = json.loads(CORE_LEX_SRC.read_text(encoding="utf-8"))["lexicon"]

    lex_doc = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    lex = lex_doc["lexicon"]

    missing_inv = {}
    added_words = []
    for r in core100_rows:
        w = r["target"].lower()
        if w not in cur_targets:
            cur_rows.append(r)
            cur_targets.add(w)
            missing_inv[w] = r["senses"]
            if w in core100_lex:
                lex[w] = core100_lex[w]
            added_words.append(w)

    if not added_words:
        print("[OK] All 100 core words are already present.")
        return

    print(f"[INFO] Encoding glosses for {len(added_words)} restored core words ...", flush=True)
    enc = IndoBERTEncoder(model_name=DEFAULT_INDOBERT_MODEL, load_mlm=False)
    new_gloss_vecs = encode_gloss_inventory(enc, missing_inv, layer_strategy="last4_avg")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    ckpt["gloss_vectors"].update(new_gloss_vecs)
    torch.save(ckpt, CKPT_PATH)

    SENSES_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cur_rows) + "\n",
        encoding="utf-8",
    )
    lex_doc["lexicon"] = lex
    LEXICON_PATH.write_text(json.dumps(lex_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[OK] Restored {len(added_words)} words -> senses.jsonl now has {len(cur_rows):,} words.")
    print(f"     Added {len(new_gloss_vecs)} gloss vectors -> {CKPT_PATH} (total: {len(ckpt['gloss_vectors']):,})")


if __name__ == "__main__":
    main()
