"""Merge existing 30-word silver data with new 70-word silver annotations & report balance."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
from typing import Dict, List, Tuple

SCRATCH_DIR = Path(
    r"C:\Users\afadh\.gemini\antigravity\brain\7ae19e64-64ce-48f9-a8f4-8aa15779268a\scratch"
)
RAW_PATH = Path("research/dataset/raw/bertual_corpus_raw.jsonl")
SENSES_PATH = Path("research/dataset/wsd/senses.jsonl")
WSD_CLEAN_PATH = Path("research/dataset/wsd/bertual_wsd_silver.jsonl")
WSD_ALL_PATH = Path("research/dataset/wsd/bertual_wsd_silver_all.jsonl")
LS_CLEAN_PATH = Path("research/dataset/ls/bertual_ls_silver.jsonl")
STATS_PATH = Path("research/dataset/wsd/silver_stats.json")

SPECIAL_LABELS = {"PROPER_NOUN", "TIDAK_ADA", "AMBIGU"}


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_annotations() -> Dict[str, Tuple[str, List[str]]]:
    ann: Dict[str, Tuple[str, List[str]]] = {}
    for idx in range(1, 7):
        p = SCRATCH_DIR / f"ann_batch_{idx}.txt"
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or "|" not in line:
                continue
            parts = line.split("|")
            if len(parts) < 3:
                continue
            rec_id, sense_id, subs_raw = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if subs_raw.upper() == "NONE" or not subs_raw:
                subs: List[str] = []
            else:
                subs = [s.strip().lower() for s in subs_raw.split(",") if s.strip()]
            ann[rec_id] = (sense_id, subs)
    return ann


def main() -> None:
    senses_rows = load_jsonl(SENSES_PATH)
    sense_upos: Dict[str, str] = {}
    word_senses: Dict[str, List[str]] = {}
    for r in senses_rows:
        w = r["target"]
        word_senses[w] = [s["sense_id"] for s in r["senses"]]
        for s in r["senses"]:
            sense_upos[s["sense_id"]] = s["upos"]

    existing_wsd_clean = load_jsonl(WSD_CLEAN_PATH)
    existing_wsd_all = load_jsonl(WSD_ALL_PATH)
    existing_ls_clean = load_jsonl(LS_CLEAN_PATH)

    # Keep only the original 30-word rows (so script is idempotent if re-run!)
    orig_30 = {r["target"] for r in senses_rows[:30]}
    existing_wsd_clean = [r for r in existing_wsd_clean if r["target"] in orig_30]
    existing_wsd_all = [r for r in existing_wsd_all if r["target"] in orig_30]
    existing_ls_clean = [r for r in existing_ls_clean if r["target"] in orig_30]

    raw_rows = load_jsonl(RAW_PATH)
    new_raw = [r for r in raw_rows if r["target"] not in orig_30]
    ann = load_annotations()

    missing = [r["id"] for r in new_raw if r["id"] not in ann]
    print(f"New raw rows: {len(new_raw)} | Annotated: {len(ann)} | Missing: {len(missing)}")
    if missing:
        print("Missing sample:", missing[:10])

    new_wsd_clean: List[dict] = []
    new_wsd_all: List[dict] = []
    new_ls_clean: List[dict] = []
    invalid_senses = 0

    for r in new_raw:
        rid = r["id"]
        if rid not in ann:
            continue
        sense_id, subs = ann[rid]
        target = r["target"]
        valid_ids = set(word_senses.get(target, []))
        if sense_id not in valid_ids and sense_id not in SPECIAL_LABELS:
            invalid_senses += 1
            sense_id = "TIDAK_ADA"

        wsd_id = rid.replace("raw_", "wsd_", 1)
        ls_id = rid.replace("raw_", "ls_", 1)
        pos_gold = sense_upos.get(sense_id, "X")

        wsd_rec = {
            "id": wsd_id,
            "sentence": r["sentence"],
            "target": target,
            "target_index": r["target_index"],
            "sense_id": sense_id,
            "pos_gold": pos_gold,
            "category": r["category"],
            "source": r["source"],
            "access_date": r.get("access_date", date.today().isoformat()),
            "license": r.get("license", "CC-BY-SA-4.0"),
            "annotators": ["A_LLM"],
            "adjudicated": False,
        }
        new_wsd_all.append(wsd_rec)

        if sense_id in valid_ids:
            new_wsd_clean.append(wsd_rec)
            # Clean single-word subs != target
            clean_subs = []
            seen_s = set()
            for s in subs:
                if s and " " not in s and s != target and s not in seen_s:
                    seen_s.add(s)
                    clean_subs.append({"word": s, "votes": 1})
            ls_rec = {
                "id": ls_id,
                "sentence": r["sentence"],
                "target": target,
                "target_index": r["target_index"],
                "sense_id": sense_id,
                "pos_gold": pos_gold,
                "category": r["category"],
                "substitutes": clean_subs,
                "multiword_substitutes": [],
                "n_annotators": 1,
                "annotators": ["A_LLM"],
                "source": r["source"],
                "access_date": r.get("access_date", date.today().isoformat()),
                "license": r.get("license", "CC-BY-SA-4.0"),
            }
            new_ls_clean.append(ls_rec)

    all_wsd_clean = existing_wsd_clean + new_wsd_clean
    all_wsd_all = existing_wsd_all + new_wsd_all
    all_ls_clean = existing_ls_clean + new_ls_clean

    # Audit per-word sense balance
    dist: Dict[str, Counter] = defaultdict(Counter)
    for r in all_wsd_clean:
        dist[r["target"]][r["sense_id"]] += 1

    under_rep = []
    for r in senses_rows:
        w = r["target"]
        for s in r["senses"]:
            sid = s["sense_id"]
            cnt = dist[w][sid]
            if cnt < 3:
                under_rep.append((w, sid, cnt))

    print(f"Invalid sense labels fixed: {invalid_senses}")
    print(f"Total WSD clean (before rare-sense balancing): {len(all_wsd_clean)}")
    print(f"Total LS clean with >=1 sub: {sum(1 for r in all_ls_clean if r['substitutes'])}")
    print(f"Senses with <3 items ({len(under_rep)} senses):")
    for w, sid, cnt in under_rep:
        print(f"  {w:10s} {sid:14s} count={cnt}")

    # Save intermediate merged files
    WSD_CLEAN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_wsd_clean) + "\n", encoding="utf-8"
    )
    WSD_ALL_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_wsd_all) + "\n", encoding="utf-8"
    )
    LS_CLEAN_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_ls_clean) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
