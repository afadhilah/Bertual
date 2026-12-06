"""Build an isolated 2,000-word Indonesian ambiguous inventory for Google Colab scale-up.

Keeps the local 100-word dataset completely untouched and writes to:
- colab/dataset_2000/senses_2000.jsonl (100 curated core words + 1,900 Wiktionary ID words = 2,000)
- colab/dataset_2000/lexicon_2000.json (aligned single-word synonyms from lexicon_seed + WordNet Bahasa)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

CORE_SENSES_PATH = Path("research/dataset/wsd/senses.jsonl")
CORE_LEXICON_PATH = Path("research/dataset/lexicon_seed.json")
OPEN_AMB_PATH = Path("research/dataset/external/open_ambiguous_senses.jsonl")
OPEN_SYN_PATH = Path("research/dataset/external/open_synonyms_merged.json")

OUT_DIR = Path("colab/dataset_2000")
OUT_SENSES = OUT_DIR / "senses_2000.jsonl"
OUT_LEXICON = OUT_DIR / "lexicon_2000.json"

TARGET_TOTAL = 2000


def main() -> None:
    core_rows = [
        json.loads(l) for l in CORE_SENSES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    core_lex = json.loads(CORE_LEXICON_PATH.read_text(encoding="utf-8"))["lexicon"]

    open_syns_raw = json.loads(OPEN_SYN_PATH.read_text(encoding="utf-8"))
    open_syns: Dict[str, List[str]] = open_syns_raw.get("synonyms", open_syns_raw)

    open_amb = [
        json.loads(l) for l in OPEN_AMB_PATH.read_text(encoding="utf-8").splitlines() if l.strip()
    ]

    existing = {r["target"].lower() for r in core_rows}
    out_rows = list(core_rows)
    out_lex: Dict[str, Dict[str, List[str]]] = {k: dict(v) for k, v in core_lex.items()}

    # Partition candidates: Tier 1 (has verified WordNet synonyms) first, Tier 2 (Wiktionary >=2 senses) second
    tier1 = []
    tier2 = []
    for rec in open_amb:
        w = rec.get("target", "").lower().strip()
        if not w.isalpha() or len(w) < 3 or len(w) > 14 or w in existing:
            continue
        senses = [
            s for s in rec.get("senses", [])
            if s.get("gloss") and len(s["gloss"].strip()) >= 8
        ]
        if len(senses) < 2:
            continue
        syns = [
            s.lower().strip()
            for s in open_syns.get(w, [])
            if s.strip() and " " not in s.strip() and s.lower().strip() != w
        ]
        if syns:
            tier1.append((w, senses[:3], syns[:6]))
        else:
            tier2.append((w, senses[:3], []))

    print(f"Available clean candidates: Tier 1 (with verified synonyms)={len(tier1)}, Tier 2={len(tier2)}")

    added_t1 = 0
    added_t2 = 0
    for tier_idx, pool in ((1, tier1), (2, tier2)):
        for w, raw_senses, syns in pool:
            if len(out_rows) >= TARGET_TOTAL:
                break
            if w in existing:
                continue
            formatted_senses = []
            word_lex: Dict[str, List[str]] = {}
            for i, s in enumerate(raw_senses, start=1):
                sid = f"{w}_{i:02d}"
                upos = s.get("upos") or "NOUN"
                gloss = s["gloss"].strip()
                formatted_senses.append(
                    {
                        "sense_id": sid,
                        "label": f"makna_{i:02d}",
                        "upos": upos,
                        "gloss": gloss,
                        "examples": [
                            f"Penggunaan kata {w} dalam konteks makna {i} (acuan Wiktionary ID).",
                            f"Kalimat contoh kedua untuk {w} sesuai definisi {sid}.",
                        ],
                    }
                )
                word_lex[sid] = syns

            # Heuristic category: cross-POS senses -> homonym, same-POS -> polysemy
            upos_set = {s["upos"] for s in formatted_senses}
            cat = "homonym" if len(upos_set) > 1 else "polysemy"

            out_rows.append({"target": w, "category": cat, "senses": formatted_senses})
            out_lex[w] = word_lex
            existing.add(w)
            if tier_idx == 1:
                added_t1 += 1
            else:
                added_t2 += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_SENSES.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n",
        encoding="utf-8",
    )
    lex_doc = {
        "version": "colab-2000-v1",
        "notes": (
            "Isolated 2,000-word Colab scale-up inventory: 100 curated core words + "
            f"{added_t1} Wiktionary+WordNet words + {added_t2} Wiktionary-only words."
        ),
        "lexicon": out_lex,
    }
    OUT_LEXICON.write_text(json.dumps(lex_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    n_hom = sum(1 for r in out_rows if r["category"] == "homonym")
    n_pol = sum(1 for r in out_rows if r["category"] == "polysemy")
    n_senses = sum(len(r["senses"]) for r in out_rows)
    print(f"[OK] Built {len(out_rows)} words ({n_hom} homonyms, {n_pol} polysemes, {n_senses} total senses).")
    print(f"     Core: {len(core_rows)} | Tier 1 (+WordNet): {added_t1} | Tier 2 (Wiktionary): {added_t2}")
    print(f"     Saved -> {OUT_SENSES} ({OUT_SENSES.stat().st_size / 1024:.1f} KB)")
    print(f"     Saved -> {OUT_LEXICON} ({OUT_LEXICON.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
