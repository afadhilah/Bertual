"""Expand BERTual WSD inventory to ALL 22,929 KBBI ambiguous words (>=2 senses) without retraining.

Uses your already-trained 2-Stage `wsd_gloss_biencoder.pt` projection weights (`ctx_proj` & `gloss_proj`)
and batch-encodes all ~57,598 glosses on GPU in ~40 seconds (stored as float16, ~85 MB).

Features:
1. Includes ALL clean single-word alphabetic ambiguous words (>=2 senses, capped at 4 senses/word)
   from `bertual_full_2stage_export/senses_full.jsonl` (~22,929 words).
2. Uses curated clean 2-sense definitions & synonyms for the 100 core words (bisa, apel, tahu, kali,
   genting, rapat, bulan, bunga, cair, virus, etc.) so common words have spotless glosses.
3. Enriches per-sense synonyms by combining `lexicon_full.json` + automatic single-word extraction
   from semicolon-delimited gloss definitions (excluding stopwords).
4. Saves drop-in `senses.jsonl`, `lexicon_seed.json`, and `wsd_gloss_biencoder.pt` (~85 MB fp16).

Usage (Colab A100 / L4 GPU):
    python colab/expand_all_ambiguous_glosses.py \
        --export-dir /content/drive/MyDrive/Bertual/bertual_full_2stage_export \
        --base-ckpt /content/drive/MyDrive/Bertual/bertual_2stage_out/wsd_gloss_biencoder.pt \
        --out-dir /content/drive/MyDrive/Bertual/bertual_full22k_out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.encoders.indobert_encoder import DEFAULT_INDOBERT_MODEL, IndoBERTEncoder
from nlp_engine.understanding.wsd_gloss import build_gloss_text

_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "atau", "ini", "itu",
    "tersebut", "adalah", "ialah", "oleh", "sebagai", "karena", "sebab", "jika", "bila",
    "agar", "supaya", "bahwa", "saat", "ketika", "sambil", "sangat", "amat", "tentang",
    "para", "sang", "si", "juga", "hanya", "saja", "pun", "tidak", "bukan", "sudah",
    "telah", "belum", "secara", "serta", "tetapi", "tapi", "namun", "sedangkan",
    "sementara", "saya", "aku", "kamu", "dia", "ia", "kami", "kita", "mereka", "dsb",
    "dll", "spt", "ttg", "tsb", "yg", "dlm", "pd", "utk", "dgn", "dr", "kpd", "thd",
}


def extract_gloss_synonyms(gloss: str, target: str) -> List[str]:
    """Extract clean single-word synonyms from semicolon-delimited Indonesian dictionary glosses."""
    if not gloss:
        return []
    # Strip parenthetical notes like "(kuasa melakukan sesuatu)"
    cleaned = re.sub(r"\([^)]*\)", "", gloss)
    # Split ONLY on semicolons ';' (in Indonesian dictionaries, ';' separates true synonyms,
    # whereas ',' separates enumerated examples like "sumur, sungai, danau"!).
    parts = re.split(r";", cleaned)
    out: List[str] = []
    seen = {target.lower()}
    for part in parts:
        tok = part.strip().lower().strip(".:!?\"'")
        if (
            tok
            and tok.isalpha()
            and 3 <= len(tok) <= 18
            and tok not in _STOPWORDS
            and tok not in seen
        ):
            seen.add(tok)
            out.append(tok)
    return out[:4]


def encode_glosses_gpu_fp16(
    encoder: IndoBERTEncoder,
    sids: List[str],
    texts: List[str],
    layer_strategy: str = "last4_avg",
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    """Batch-encode gloss texts on GPU and store as compact float16 vectors."""
    vecs: Dict[str, np.ndarray] = {}
    n = len(texts)
    for start in range(0, n, batch_size):
        b_sids = sids[start : start + batch_size]
        b_texts = texts[start : start + batch_size]
        enc = encoder.tokenizer(
            b_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        ).to(encoder.device)
        with torch.no_grad():
            out = encoder.encoder(**enc, output_hidden_states=True)
            if layer_strategy == "last":
                hidden = out.last_hidden_state
            else:
                hidden = torch.stack(out.hidden_states[-4:], dim=0).mean(dim=0)
            lengths = enc["attention_mask"].sum(dim=1)
            for bi, sid in enumerate(b_sids):
                L = int(lengths[bi].item())
                v = hidden[bi, 1 : L - 1].mean(dim=0) if L > 2 else hidden[bi, :L].mean(dim=0)
                vecs[sid] = v.cpu().numpy().astype(np.float16)

        done = min(start + batch_size, n)
        if done % 5000 < batch_size or done == n:
            print(f"  [INFO] Encoded {done:,}/{n:,} glosses (fp16)...", flush=True)
    return vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Expand BERTual WSD to all ~22,929 KBBI ambiguous words.")
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--base-ckpt", type=Path, required=True, help="Trained 2-Stage wsd_gloss_biencoder.pt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-senses", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=2.05)
    parser.add_argument("--model", type=str, default=DEFAULT_INDOBERT_MODEL)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    senses_full_path = args.export_dir / "senses_full.jsonl"
    lex_full_path = args.export_dir / "lexicon_full.json"

    # Load curated 100 core words (spotless glosses & per-sense synonyms)
    core100_path = PROJECT_ROOT / "colab/dataset_2000/senses_2000.jsonl"
    core100_lex_path = PROJECT_ROOT / "colab/dataset_2000/lexicon_2000.json"
    core100_rows = [
        json.loads(l) for l in core100_path.read_text(encoding="utf-8").splitlines() if l.strip()
    ][:100]
    core100_map = {r["target"].lower(): r for r in core100_rows}
    core100_lex = json.loads(core100_lex_path.read_text(encoding="utf-8"))["lexicon"]

    lex_full: Dict[str, Dict[str, List[str]]] = (
        json.loads(lex_full_path.read_text(encoding="utf-8")).get("lexicon", {})
        if lex_full_path.exists()
        else {}
    )

    out_rows: List[dict] = []
    out_lex: Dict[str, Dict[str, List[str]]] = {}
    seen_targets = set()

    # 1. Insert curated 100 core words first
    for w, r in core100_map.items():
        out_rows.append(r)
        seen_targets.add(w)
        if w in core100_lex:
            out_lex[w] = core100_lex[w]

    # 2. Add ALL remaining clean single-word ambiguous words (>=2 senses) from KBBI senses_full.jsonl
    for line in senses_full_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        w = rec.get("target", "").lower().strip()
        if (
            not w
            or w in seen_targets
            or not w.isalpha()
            or len(w) < 3
            or len(w) > 16
            or w in _STOPWORDS
        ):
            continue
        raw_senses = [s for s in rec.get("senses", []) if s.get("gloss", "").strip()]
        if len(raw_senses) < 2:
            continue

        kept_senses = raw_senses[: args.max_senses]
        out_rows.append(
            {
                "target": w,
                "category": rec.get("category", "polysemy"),
                "senses": kept_senses,
            }
        )
        seen_targets.add(w)

        # Build per-sense synonyms: lexicon_full[w][sid] + extracted single-word gloss synonyms
        word_lex: Dict[str, List[str]] = {}
        existing_word_lex = lex_full.get(w, {})
        for s in kept_senses:
            sid = s["sense_id"]
            syns: List[str] = []
            seen_s = {w}
            for cand in existing_word_lex.get(sid, []):
                cl = cand.lower().strip()
                if cl and " " not in cl and cl not in seen_s and cl not in _STOPWORDS:
                    seen_s.add(cl)
                    syns.append(cl)
            for cand in extract_gloss_synonyms(s["gloss"], w):
                if cand not in seen_s:
                    seen_s.add(cand)
                    syns.append(cand)
            if syns:
                word_lex[sid] = syns[:6]
        if word_lex:
            out_lex[w] = word_lex

    # Collect all gloss texts to encode
    all_sids: List[str] = []
    all_texts: List[str] = []
    for r in out_rows:
        w = r["target"]
        for s in r["senses"]:
            all_sids.append(s["sense_id"])
            all_texts.append(build_gloss_text(w, s))

    print(
        f"[INFO] Built full ambiguous inventory: {len(out_rows):,} words | "
        f"{len(all_sids):,} glosses | {len(out_lex):,} words with per-sense synonyms",
        flush=True,
    )

    # 3. Batch-encode all glosses on GPU in fp16
    encoder = IndoBERTEncoder(model_name=args.model, load_mlm=False)
    print(f"[INFO] Encoding {len(all_sids):,} glosses on {encoder.device} (bs={args.batch_size}) ...", flush=True)
    gloss_vecs_fp16 = encode_glosses_gpu_fp16(
        encoder, all_sids, all_texts, layer_strategy="last4_avg", batch_size=args.batch_size
    )

    # 4. Load trained 2-Stage weights & save expanded drop-in checkpoint
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    ckpt["gloss_vectors"] = gloss_vecs_fp16
    ckpt["temperature"] = float(args.temperature)

    out_senses = args.out_dir / "senses.jsonl"
    out_lex_path = args.out_dir / "lexicon_seed.json"
    out_ckpt = args.out_dir / "wsd_gloss_biencoder.pt"

    out_senses.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8"
    )
    out_lex_path.write_text(
        json.dumps(
            {
                "version": "kbbi-full-ambiguous-22k",
                "notes": (
                    f"All {len(out_rows):,} clean single-word ambiguous Indonesian words (>=2 senses) "
                    f"with per-sense synonyms ({len(out_lex):,} words covered)."
                ),
                "lexicon": out_lex,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    torch.save(ckpt, out_ckpt)

    print(f"\n[OK] Done in {time.time() - t0:.1f}s!")
    print(f"     {out_senses} ({out_senses.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"     {out_lex_path} ({out_lex_path.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"     {out_ckpt} ({out_ckpt.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
