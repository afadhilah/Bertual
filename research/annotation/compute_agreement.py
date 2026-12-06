"""Inter-annotator agreement utilities for BERTual (WSD & Lexical Substitution).

Supports:
- Cohen's kappa (2 annotators) for WSD, overall + per-word + per-category.
- Krippendorff's alpha (nominal, >= 2 annotators) for WSD.
- Pairwise Jaccard overlap for free-proposal Lexical Substitution (LS07).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def cohens_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute unweighted Cohen's kappa between two equal-length label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sequences must have identical length.")
    n = len(labels_a)
    if n == 0:
        return 0.0

    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    counts_a: Dict[str, int] = defaultdict(int)
    counts_b: Dict[str, int] = defaultdict(int)
    for a, b in zip(labels_a, labels_b):
        counts_a[a] += 1
        counts_b[b] += 1

    categories = set(counts_a) | set(counts_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)

    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return (observed - expected) / (1.0 - expected)


def krippendorff_alpha_nominal(ratings_by_item: Sequence[Sequence[Optional[str]]]) -> float:
    """Compute nominal Krippendorff's alpha for >=2 annotators (None = missing)."""
    total_pairs = 0.0
    observed_disagreement = 0.0
    value_counts: Dict[str, float] = defaultdict(float)

    for item_ratings in ratings_by_item:
        valid = [r for r in item_ratings if r is not None]
        m = len(valid)
        if m < 2:
            continue
        for v in valid:
            value_counts[v] += 1.0
        disagreements = 0
        for i in range(m):
            for j in range(i + 1, m):
                if valid[i] != valid[j]:
                    disagreements += 1
        # Each unordered pair contributes 2/(m-1) to coincidence matrix normalization
        observed_disagreement += (2.0 * disagreements) / (m - 1)
        total_pairs += m

    if total_pairs <= 1:
        return 0.0

    d_o = observed_disagreement / total_pairs
    total_n = sum(value_counts.values())
    if total_n <= 1:
        return 0.0

    same_expected = sum(c * (c - 1.0) for c in value_counts.values())
    d_e = 1.0 - (same_expected / (total_n * (total_n - 1.0)))

    if abs(d_e) < 1e-12:
        return 1.0 if abs(d_o) < 1e-12 else 0.0
    return 1.0 - (d_o / d_e)


def pairwise_jaccard_overlap(
    proposals_a: Sequence[Iterable[str]], proposals_b: Sequence[Iterable[str]]
) -> float:
    """Compute mean Jaccard similarity between two annotators' substitute sets."""
    if len(proposals_a) != len(proposals_b):
        raise ValueError("Proposal sequences must have identical length.")
    if not proposals_a:
        return 0.0

    scores: List[float] = []
    for set_a_raw, set_b_raw in zip(proposals_a, proposals_b):
        set_a: Set[str] = {w.strip().lower() for w in set_a_raw if w and w.strip()}
        set_b: Set[str] = {w.strip().lower() for w in set_b_raw if w and w.strip()}
        if not set_a and not set_b:
            scores.append(1.0)
            continue
        union = set_a | set_b
        scores.append(len(set_a & set_b) / len(union) if union else 0.0)
    return sum(scores) / len(scores)


def load_jsonl_by_id(path: Path) -> Dict[str, dict]:
    records: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records[item["id"]] = item
    return records


def compute_wsd_report(
    records_a: Dict[str, dict], records_b: Dict[str, dict]
) -> Dict[str, object]:
    """Build overall, per-word, and per-category Cohen's kappa report."""
    shared_ids = sorted(set(records_a) & set(records_b))
    labels_a = [records_a[i]["sense_id"] for i in shared_ids]
    labels_b = [records_b[i]["sense_id"] for i in shared_ids]

    by_word: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))
    by_cat: Dict[str, Tuple[List[str], List[str]]] = defaultdict(lambda: ([], []))

    for item_id in shared_ids:
        rec_a = records_a[item_id]
        rec_b = records_b[item_id]
        word = rec_a.get("target") or rec_a.get("target_word", "unknown")
        cat = rec_a.get("category", "unknown")
        by_word[word][0].append(rec_a["sense_id"])
        by_word[word][1].append(rec_b["sense_id"])
        by_cat[cat][0].append(rec_a["sense_id"])
        by_cat[cat][1].append(rec_b["sense_id"])

    return {
        "n_shared": len(shared_ids),
        "overall_cohens_kappa": round(cohens_kappa(labels_a, labels_b), 4),
        "per_category": {
            cat: {
                "n": len(pair[0]),
                "cohens_kappa": round(cohens_kappa(pair[0], pair[1]), 4),
            }
            for cat, pair in sorted(by_cat.items())
        },
        "per_word": {
            word: {
                "n": len(pair[0]),
                "cohens_kappa": round(cohens_kappa(pair[0], pair[1]), 4),
            }
            for word, pair in sorted(by_word.items())
        },
    }


def _run_self_test() -> None:
    assert abs(cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) - 1.0) < 1e-9
    alpha = krippendorff_alpha_nominal([["a", "a", "a"], ["b", "b", "b"], ["a", "b", "a"]])
    assert 0.0 < alpha < 1.0
    ov = pairwise_jaccard_overlap([["mampu", "dapat"], ["racun"]], [["mampu", "sanggup"], ["racun"]])
    assert abs(ov - ((1 / 3) + 1.0) / 2) < 1e-9
    print("Self-test passed: cohens_kappa, krippendorff_alpha_nominal, pairwise_jaccard_overlap OK.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute BERTual inter-annotator agreement.")
    parser.add_argument("--wsd-a", type=Path, help="JSONL file from annotator A (WSD)")
    parser.add_argument("--wsd-b", type=Path, help="JSONL file from annotator B (WSD)")
    parser.add_argument("--self-test", action="store_true", help="Run built-in sanity checks")
    args = parser.parse_args()

    if args.self_test:
        _run_self_test()
        return

    if args.wsd_a and args.wsd_b:
        report = compute_wsd_report(load_jsonl_by_id(args.wsd_a), load_jsonl_by_id(args.wsd_b))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
