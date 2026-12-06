"""Collect, filter, and deduplicate candidate sentences for BERTual-WSD & BERTual-LS.

Reads raw text files (one article/paragraph per line or free text) from `research/dataset/raw/`,
finds occurrences of target words defined in `research/dataset/wsd/senses.jsonl`,
computes exact position-based `target_index`, removes exact/near-duplicate sentences,
and outputs an unlabeled JSONL file ready for annotation.

Usage:
    python research/dataset/collect_sentences.py \
        --input research/dataset/raw/sample.txt \
        --source wikipedia_id \
        --license CC-BY-SA-4.0 \
        --max-per-word 10 \
        --output research/dataset/annotation/pilot/pilot_unlabeled.jsonl
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Dict, Iterable, List, Set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.preprocessing.normalizer import normalize_text
from nlp_engine.preprocessing.tokenizer import tokenize_words

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def load_target_categories(senses_path: Path) -> Dict[str, str]:
    """Load {target_lower: category} from senses.jsonl."""
    mapping: Dict[str, str] = {}
    for line in senses_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        mapping[rec["target"].lower()] = rec["category"]
    return mapping


def split_sentences(raw_text: str) -> List[str]:
    """Split raw Indonesian text into normalized candidate sentences."""
    sentences: List[str] = []
    for paragraph in raw_text.splitlines():
        cleaned = normalize_text(paragraph)
        if not cleaned:
            continue
        for sent in _SENT_SPLIT_RE.split(cleaned):
            sent = sent.strip()
            if sent:
                sentences.append(sent)
    return sentences


def _token_jaccard(tokens_a: Set[str], tokens_b: Set[str]) -> float:
    if not tokens_a and not tokens_b:
        return 1.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union) if union else 0.0


def is_near_duplicate(
    cand_tokens: Set[str],
    existing_token_sets: List[Set[str]],
    threshold: float = 0.85,
) -> bool:
    """Return True if candidate sentence has Jaccard similarity >= threshold with any seen sentence."""
    for prev in existing_token_sets:
        if _token_jaccard(cand_tokens, prev) >= threshold:
            return True
    return False


def collect_candidates(
    raw_texts: Iterable[str],
    target_categories: Dict[str, str],
    source: str,
    license_name: str,
    min_tokens: int = 6,
    max_tokens: int = 40,
    max_per_word: int = 10,
    dedup_threshold: float = 0.85,
    only_words: Set[str] | None = None,
) -> List[dict]:
    """Extract deduplicated sentence candidates with exact target_index."""
    allowed = (
        {w.lower() for w in only_words}
        if only_words
        else set(target_categories.keys())
    )
    allowed &= set(target_categories.keys())

    counts: Dict[str, int] = defaultdict(int)
    seen_token_sets_by_word: Dict[str, List[Set[str]]] = defaultdict(list)
    collected: List[dict] = []

    for block in raw_texts:
        for sent in split_sentences(block):
            tokens = tokenize_words(sent)
            word_tokens = [t for t in tokens if any(ch.isalnum() for ch in t)]
            if len(word_tokens) < min_tokens or len(word_tokens) > max_tokens:
                continue

            lower_set = {t.lower() for t in word_tokens}
            for idx, tok in enumerate(tokens):
                t_low = tok.lower()
                if t_low not in allowed:
                    continue
                if counts[t_low] >= max_per_word:
                    continue
                if is_near_duplicate(
                    lower_set, seen_token_sets_by_word[t_low], threshold=dedup_threshold
                ):
                    continue

                counts[t_low] += 1
                seen_token_sets_by_word[t_low].append(lower_set)
                collected.append(
                    {
                        "id": f"cand_{t_low}_{counts[t_low]:04d}",
                        "sentence": sent,
                        "target": t_low,
                        "target_index": idx,
                        "category": target_categories[t_low],
                        "source": source,
                        "license": license_name,
                    }
                )
                # Avoid picking multiple targets from the exact same sentence in one pass
                break

    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect and deduplicate candidate sentences.")
    parser.add_argument("--input", type=Path, required=True, help="Raw .txt file or folder of .txt files")
    parser.add_argument(
        "--senses",
        type=Path,
        default=Path("research/dataset/wsd/senses.jsonl"),
    )
    parser.add_argument("--source", type=str, required=True, help="Source name or URL")
    parser.add_argument("--license", type=str, required=True, help="Source license (e.g. CC-BY-SA-4.0)")
    parser.add_argument("--max-per-word", type=int, default=10)
    parser.add_argument("--words", nargs="*", default=None, help="Optional subset of target words")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/dataset/annotation/pilot/pilot_unlabeled.jsonl"),
    )
    args = parser.parse_args()

    target_categories = load_target_categories(args.senses)
    files = sorted(args.input.glob("*.txt")) if args.input.is_dir() else [args.input]
    raw_texts = [f.read_text(encoding="utf-8") for f in files]

    records = collect_candidates(
        raw_texts=raw_texts,
        target_categories=target_categories,
        source=args.source,
        license_name=args.license,
        max_per_word=args.max_per_word,
        only_words=set(args.words) if args.words else None,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    print(f"[INFO] Collected {len(records)} deduplicated candidate sentences -> {args.output}")


if __name__ == "__main__":
    main()
