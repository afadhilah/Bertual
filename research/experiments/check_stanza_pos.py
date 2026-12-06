"""Quick verification script for Stanza Indonesian UPOS tagging (dataset.md §10 #3).

Tests how Stanza tags 'bisa', 'mampu', 'dapat' (expecting AUX for modal/ability sense
and NOUN for venom sense, consistent with UD Indonesian GSD).

Usage:
    python research/experiments/check_stanza_pos.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


SAMPLE_CASES = [
    ("Saya bisa menyelesaikan pekerjaan ini sebelum sore.", 1, "bisa", "AUX"),
    ("Saya mampu menyelesaikan pekerjaan ini sebelum sore.", 1, "mampu", "AUX"),
    ("Saya dapat menyelesaikan pekerjaan ini sebelum sore.", 1, "dapat", "AUX"),
    ("Ular kobra itu memiliki bisa yang sangat mematikan.", 4, "bisa", "NOUN"),
    ("Saya bisa lari cepat karena ular itu memiliki bisa.", 1, "bisa", "AUX"),
    ("Saya bisa lari cepat karena ular itu memiliki bisa.", 8, "bisa", "NOUN"),
]


def main() -> None:
    try:
        import stanza  # type: ignore
    except ModuleNotFoundError as exc:
        if exc.name == "stanza":
            print(
                "[INFO] Paket 'stanza' belum terpasang di .venv Anda.\n"
                "Jalankan: pip install stanza\n"
                "Lalu jalankan ulang skrip ini untuk mengunduh model bahasa Indonesia (~250 MB) dan mengecek label UPOS."
            )
            return
        raise

    stanza.download("id", processors="tokenize,pos", verbose=False)
    nlp = stanza.Pipeline("id", processors="tokenize,pos", tokenize_pretokenized=False, verbose=False)

    results = []
    for sentence, target_idx, target_word, expected_upos in SAMPLE_CASES:
        doc = nlp(sentence)
        words = [w for sent in doc.sentences for w in sent.words]
        pred_word = words[target_idx].text if target_idx < len(words) else None
        pred_upos = words[target_idx].upos if target_idx < len(words) else None
        row = {
            "sentence": sentence,
            "target": target_word,
            "target_index": target_idx,
            "stanza_token": pred_word,
            "stanza_upos": pred_upos,
            "expected_upos": expected_upos,
            "match": pred_upos == expected_upos,
        }
        results.append(row)
        print(
            f"[{'OK' if row['match'] else 'DIFF'}] '{target_word}' (idx={target_idx}) -> "
            f"stanza={pred_upos} (expected={expected_upos}) | {sentence}"
        )

    out_path = PROJECT_ROOT / "research/experiments/results/stanza_pos_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[INFO] Saved report to {out_path}")


if __name__ == "__main__":
    main()
