"""Convert between BERTual JSONL and annotator-friendly CSV (Excel / Google Sheets).

Features:
- Highlights the exact target occurrence using [[target]] based on `target_index`
  so annotators never mislabel duplicate words in the same sentence.
- Embeds the word's sense options (from `senses.jsonl`) right next to each row.
- Imports completed annotator CSVs back into `dataset.md`-compliant WSD & LS JSONL.

Usage:
    # 1. Export JSONL -> CSV for an annotator
    python research/annotation/pilot_sheet_tools.py export-csv \
        --input research/dataset/wsd/pilot_sample.jsonl \
        --output research/dataset/annotation/pilot/sheet_A1.csv

    # 2. Import filled CSV -> WSD JSONL (for compute_agreement.py) + LS JSONL
    python research/annotation/pilot_sheet_tools.py import-csv \
        --input research/dataset/annotation/pilot/sheet_A1.csv \
        --annotator A1 \
        --wsd-output research/dataset/annotation/pilot/wsd_A1.jsonl \
        --ls-output research/dataset/annotation/pilot/ls_A1.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.preprocessing.tokenizer import tokenize_words

CSV_COLUMNS = [
    "id",
    "target",
    "category",
    "target_index",
    "sentence",
    "highlighted_sentence",
    "sense_options",
    "sense_id_label",
    "ls_substitutes",
    "ls_multiword",
    "note",
    "source",
    "license",
]


def load_senses_index(senses_path: Path) -> Dict[str, dict]:
    index: Dict[str, dict] = {}
    for line in senses_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        index[rec["target"].lower()] = rec
    return index


def highlight_target_in_sentence(sentence: str, target_index: int) -> str:
    """Wrap the token at target_index with [[...]] for unambiguous visual inspection."""
    tokens = tokenize_words(sentence)
    if 0 <= target_index < len(tokens):
        tokens[target_index] = f"[[{tokens[target_index]}]]"
    return " ".join(tokens)


def format_sense_options(word_entry: Optional[dict]) -> str:
    if not word_entry:
        return "TIDAK_ADA | AMBIGU"
    parts = [
        f"{s['sense_id']} ({s['upos']}): {s['gloss']}"
        for s in word_entry.get("senses", [])
    ]
    parts.append("TIDAK_ADA | AMBIGU | PROPER_NOUN")
    return " ; ".join(parts)


def export_jsonl_to_csv(
    input_jsonl: Path,
    output_csv: Path,
    senses_path: Path,
    prefill_labels: bool = False,
) -> int:
    senses_index = load_senses_index(senses_path)
    records = [
        json.loads(line)
        for line in input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig adds BOM so Microsoft Excel opens Indonesian characters cleanly
    with output_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            target = (rec.get("target") or rec.get("target_word", "")).lower()
            idx = int(rec["target_index"])
            sent = rec["sentence"]
            writer.writerow(
                {
                    "id": rec["id"],
                    "target": target,
                    "category": rec.get("category", senses_index.get(target, {}).get("category", "")),
                    "target_index": idx,
                    "sentence": sent,
                    "highlighted_sentence": highlight_target_in_sentence(sent, idx),
                    "sense_options": format_sense_options(senses_index.get(target)),
                    "sense_id_label": rec.get("sense_id", "") if prefill_labels else "",
                    "ls_substitutes": "",
                    "ls_multiword": "",
                    "note": "",
                    "source": rec.get("source", ""),
                    "license": rec.get("license", ""),
                }
            )
    return len(records)


def _split_csv_words(raw: str) -> List[str]:
    if not raw or not raw.strip():
        return []
    parts = [p.strip() for p in raw.replace(";", ",").split(",")]
    return [p for p in parts if p]


def import_csv_to_jsonl(
    input_csv: Path,
    annotator_id: str,
    senses_path: Path,
    wsd_output: Path,
    ls_output: Optional[Path] = None,
) -> int:
    senses_index = load_senses_index(senses_path)
    sense_to_upos: Dict[str, str] = {}
    for entry in senses_index.values():
        for s in entry.get("senses", []):
            sense_to_upos[s["sense_id"]] = s["upos"]

    wsd_rows: List[dict] = []
    ls_rows: List[dict] = []

    with input_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            sense_label = (row.get("sense_id_label") or "").strip()
            if not sense_label:
                continue
            target = row["target"].strip().lower()
            target_idx = int(row["target_index"])
            pos_gold = sense_to_upos.get(sense_label, "X")

            wsd_rows.append(
                {
                    "id": row["id"].strip(),
                    "sentence": row["sentence"].strip(),
                    "target": target,
                    "target_index": target_idx,
                    "sense_id": sense_label,
                    "pos_gold": pos_gold,
                    "category": row.get("category", "").strip(),
                    "source": row.get("source", "").strip(),
                    "license": row.get("license", "").strip(),
                    "annotators": [annotator_id],
                    "adjudicated": False,
                    "note": row.get("note", "").strip(),
                }
            )

            subs = _split_csv_words(row.get("ls_substitutes", ""))
            multi = _split_csv_words(row.get("ls_multiword", ""))
            ls_rows.append(
                {
                    "id": row["id"].strip(),
                    "sentence": row["sentence"].strip(),
                    "target": target,
                    "target_index": target_idx,
                    "sense_id": sense_label,
                    "pos_gold": pos_gold,
                    "annotator": annotator_id,
                    "substitutes": subs,
                    "multiword_substitutes": multi,
                    "source": row.get("source", "").strip(),
                    "license": row.get("license", "").strip(),
                }
            )

    wsd_output.parent.mkdir(parents=True, exist_ok=True)
    wsd_output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in wsd_rows) + ("\n" if wsd_rows else ""),
        encoding="utf-8",
    )

    if ls_output is not None:
        ls_output.parent.mkdir(parents=True, exist_ok=True)
        ls_output.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in ls_rows) + ("\n" if ls_rows else ""),
            encoding="utf-8",
        )

    return len(wsd_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export/Import BERTual annotation sheets (JSONL <-> CSV).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-csv", help="Export JSONL to annotator CSV")
    p_exp.add_argument("--input", type=Path, required=True)
    p_exp.add_argument("--output", type=Path, required=True)
    p_exp.add_argument("--senses", type=Path, default=Path("research/dataset/wsd/senses.jsonl"))
    p_exp.add_argument("--prefill", action="store_true")

    p_imp = sub.add_parser("import-csv", help="Import filled annotator CSV to JSONL")
    p_imp.add_argument("--input", type=Path, required=True)
    p_imp.add_argument("--annotator", type=str, required=True)
    p_imp.add_argument("--senses", type=Path, default=Path("research/dataset/wsd/senses.jsonl"))
    p_imp.add_argument("--wsd-output", type=Path, required=True)
    p_imp.add_argument("--ls-output", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "export-csv":
        n = export_jsonl_to_csv(args.input, args.output, args.senses, prefill_labels=args.prefill)
        print(f"[INFO] Exported {n} rows -> {args.output}")
    elif args.cmd == "import-csv":
        n = import_csv_to_jsonl(args.input, args.annotator, args.senses, args.wsd_output, args.ls_output)
        print(f"[INFO] Imported {n} labeled rows -> {args.wsd_output}")


if __name__ == "__main__":
    main()
