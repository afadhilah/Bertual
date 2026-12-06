"""Build open-licensed Indonesian ambiguous word inventory & synonym lexicon.

Combines two legal open-licensed lexical resources:
1. Wiktionary Bahasa Indonesia via Kaikki.org (`id-extract.jsonl.gz`, CC BY-SA 4.0)
   -> Extracts Indonesian single words with >= 2 distinct senses (glosses + UPOS + synonyms).
2. WordNet Bahasa (`wn-msa-all.tab`, MIT License, NTU / Francis Bond Lab)
   -> Extracts Indonesian synset-grouped synonyms (`I` = Indonesian, `B` = Both ID/MS).

Outputs:
- `research/dataset/external/open_ambiguous_senses.jsonl` (CC BY-SA 4.0)
- `research/dataset/external/open_synonyms_merged.json` (CC BY-SA 4.0 + MIT)
- `research/dataset/external/open_lexicon_stats.json`

Usage:
    python research/dataset/build_open_lexicon.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys
from typing import Dict, List, Set

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

WIKTI_URL = "https://kaikki.org/dictionary/downloads/id/id-extract.jsonl.gz"
WORDNET_URLS = [
    "https://raw.githubusercontent.com/bond-lab/Bahasa-Wordnet/master/wn-msa-all.tab",
    "https://raw.githubusercontent.com/limaginaire/Bahasa-Wordnet/master/wn-msa-all.tab",
]

_WORD_RE = re.compile(r"^[a-z]+$")
_POS_TO_UPOS = {
    "noun": "NOUN",
    "verb": "VERB",
    "adj": "ADJ",
    "adv": "ADV",
    "aux": "AUX",
    "pron": "PRON",
    "prep": "ADP",
    "conj": "CCONJ",
    "num": "NUM",
    "det": "DET",
    "part": "PART",
    "intj": "INTJ",
}


def download_file(urls: List[str], dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[INFO] Using cached {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in urls:
        try:
            print(f"[INFO] Downloading {url} -> {dest} ...", flush=True)
            with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "BERTualResearchBot/0.3"}) as r:
                r.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            print(f"  -> saved {dest.stat().st_size / 1e6:.2f} MB", flush=True)
            return dest
        except Exception as exc:
            print(f"[WARN] Failed {url}: {exc}")
            last_err = exc
    raise RuntimeError(f"All download URLs failed: {last_err}")


def parse_wordnet_bahasa(tab_path: Path) -> Dict[str, Set[str]]:
    """Parse wn-msa-all.tab into {word: set_of_synonyms} using good-quality Indonesian synsets."""
    synset_words: Dict[str, Set[str]] = defaultdict(set)
    with tab_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            synset_id, lang, goodness, lemma = parts[0], parts[1], parts[2], parts[3].strip().lower()
            # Keep ONLY human-verified Indonesian ('I') or Both ('B') entries ('Y'); drop noisy machine-translated 'O'
            if lang not in {"I", "B"} or goodness != "Y":
                continue
            if not _WORD_RE.match(lemma) or len(lemma) < 3:
                continue
            synset_words[synset_id].add(lemma)

    word_to_syns: Dict[str, Set[str]] = defaultdict(set)
    for words in synset_words.values():
        if len(words) < 2:
            continue
        for w in words:
            word_to_syns[w].update(x for x in words if x != w)
    return word_to_syns


def parse_wiktionary_id(gz_path: Path, max_senses_per_word: int = 4) -> tuple[Dict[str, List[dict]], Dict[str, Set[str]]]:
    """Stream id-extract.jsonl.gz and extract Indonesian words with >=2 distinct glosses."""
    raw_senses: Dict[str, List[dict]] = defaultdict(list)
    wikti_syns: Dict[str, Set[str]] = defaultdict(set)

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            if rec.get("lang_code") != "id":
                continue
            word = (rec.get("word") or "").strip().lower()
            if not _WORD_RE.match(word) or len(word) < 2:
                continue

            upos = _POS_TO_UPOS.get((rec.get("pos") or "").lower(), "X")
            if upos == "X":
                continue

            for s in rec.get("senses", []):
                glosses = s.get("glosses") or []
                if not glosses:
                    continue
                gloss = str(glosses[0]).strip()
                if len(gloss) < 8:
                    continue
                # Skip pure inflection/form-of stubs
                low_g = gloss.lower()
                if low_g.startswith(("bentuk ", "lihat ", "varian ", "ejaan ")):
                    continue

                raw_senses[word].append({"upos": upos, "gloss": gloss})

                for syn in s.get("synonyms", []):
                    sw = (syn.get("word") or "").strip().lower()
                    if _WORD_RE.match(sw) and sw != word and len(sw) >= 2:
                        wikti_syns[word].add(sw)

    # Deduplicate glosses per word and keep only ambiguous words (>= 2 senses)
    ambiguous: Dict[str, List[dict]] = {}
    for word, slist in raw_senses.items():
        seen_g: Set[str] = set()
        unique_senses: List[dict] = []
        for s in slist:
            key = s["gloss"].lower()[:60]
            if key in seen_g:
                continue
            seen_g.add(key)
            unique_senses.append(
                {
                    "sense_id": f"{word}_{len(unique_senses) + 1:02d}",
                    "upos": s["upos"],
                    "gloss": s["gloss"],
                }
            )
            if len(unique_senses) >= max_senses_per_word:
                break
        if len(unique_senses) >= 2:
            ambiguous[word] = unique_senses

    return ambiguous, wikti_syns


def main() -> None:
    parser = argparse.ArgumentParser(description="Build open-licensed Indonesian Wiktionary + WordNet Bahasa lexicon.")
    parser.add_argument("--raw-dir", type=Path, default=Path("research/dataset/raw/external"))
    parser.add_argument("--out-dir", type=Path, default=Path("research/dataset/external"))
    args = parser.parse_args()

    wn_path = download_file(WORDNET_URLS, args.raw_dir / "wn-msa-all.tab")
    wikti_path = download_file([WIKTI_URL], args.raw_dir / "id-extract.jsonl.gz")

    print("[INFO] Parsing WordNet Bahasa (MIT) ...", flush=True)
    wn_syns = parse_wordnet_bahasa(wn_path)
    print(f"  -> {len(wn_syns)} Indonesian words with WordNet synonyms")

    print("[INFO] Streaming Wiktionary ID (CC BY-SA 4.0) ...", flush=True)
    ambiguous_senses, wikti_syns = parse_wiktionary_id(wikti_path)
    print(f"  -> {len(ambiguous_senses)} ambiguous Indonesian words (>=2 glosses)")

    # Merge synonyms (WordNet Bahasa + Wiktionary ID)
    merged_syns: Dict[str, List[str]] = {}
    all_words = set(wn_syns.keys()) | set(wikti_syns.keys())
    for w in sorted(all_words):
        syns = sorted(wn_syns.get(w, set()) | wikti_syns.get(w, set()))
        if syns:
            merged_syns[w] = syns[:20]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    senses_out = args.out_dir / "open_ambiguous_senses.jsonl"
    syns_out = args.out_dir / "open_synonyms_merged.json"
    stats_out = args.out_dir / "open_lexicon_stats.json"

    senses_out.write_text(
        "\n".join(
            json.dumps(
                {
                    "target": w,
                    "senses": s_list,
                    "source": "Wiktionary-ID (kaikki.org)",
                    "license": "CC-BY-SA-4.0",
                },
                ensure_ascii=False,
            )
            for w, s_list in sorted(ambiguous_senses.items())
        )
        + "\n",
        encoding="utf-8",
    )

    syns_out.write_text(
        json.dumps(
            {
                "sources": ["WordNet Bahasa (MIT)", "Wiktionary-ID via kaikki.org (CC-BY-SA-4.0)"],
                "n_words": len(merged_syns),
                "synonyms": merged_syns,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Check overlap with our 30 core target words
    core_path = PROJECT_ROOT / "research/dataset/wsd/senses.jsonl"
    core_words = [
        json.loads(l)["target"]
        for l in core_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    core_in_wikti = [w for w in core_words if w in ambiguous_senses]
    core_in_syns = [w for w in core_words if w in merged_syns]

    stats = {
        "wiktionary_ambiguous_words_ge2_senses": len(ambiguous_senses),
        "wordnet_bahasa_words_with_synonyms": len(wn_syns),
        "wiktionary_words_with_synonyms": len(wikti_syns),
        "merged_words_with_synonyms": len(merged_syns),
        "core_30_in_wiktionary_ambiguous": len(core_in_wikti),
        "core_30_in_merged_synonyms": len(core_in_syns),
    }
    stats_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[INFO] Done! Stats:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
