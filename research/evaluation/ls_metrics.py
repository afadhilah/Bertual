"""Lexical Substitution evaluation metrics following SemEval-2007 (LS07).

Implements:
- `best`: vote-weighted precision of top-1 prediction (LS07 best score)
- `oot`: vote-weighted recall within top-10 predictions (LS07 out-of-ten)
- `P@1`, `P@3`: binary hit rate at top-1 / top-3
- `MRR`: Mean Reciprocal Rank against gold substitute set
"""

from __future__ import annotations

from typing import Dict, List, Sequence


def _normalize_gold(substitutes: Sequence[dict]) -> Dict[str, int]:
    gold: Dict[str, int] = {}
    for item in substitutes:
        w = str(item.get("word", "")).strip().lower()
        v = int(item.get("votes", 1))
        if w and v > 0:
            gold[w] = gold.get(w, 0) + v
    return gold


def score_single_ls_item(
    predicted_words: Sequence[str],
    gold_substitutes: Sequence[dict],
) -> Dict[str, float]:
    """Compute LS07 metrics for a single item with >=1 gold substitute."""
    gold = _normalize_gold(gold_substitutes)
    total_votes = sum(gold.values())
    if total_votes == 0:
        return {}

    preds = []
    seen = set()
    for w in predicted_words:
        wl = str(w).strip().lower()
        if wl and wl not in seen:
            seen.add(wl)
            preds.append(wl)

    # LS07 best (top-1 guess): weight(guess) / total_votes (single best guess)
    best = (gold.get(preds[0], 0) / total_votes) if preds else 0.0

    # LS07 oot (top-10 guesses): sum(weight(g) for g in top10) / total_votes
    top10 = preds[:10]
    oot = sum(gold.get(w, 0) for w in top10) / total_votes

    p_at_1 = 1.0 if (preds and preds[0] in gold) else 0.0
    p_at_3 = 1.0 if any(w in gold for w in preds[:3]) else 0.0

    mrr = 0.0
    for rank, w in enumerate(preds, start=1):
        if w in gold:
            mrr = 1.0 / rank
            break

    return {
        "best": best,
        "oot": oot,
        "P@1": p_at_1,
        "P@3": p_at_3,
        "MRR": mrr,
    }


def aggregate_ls_metrics(
    predictions: Sequence[Sequence[str]],
    records: Sequence[dict],
) -> Dict[str, object]:
    """Aggregate LS07 metrics overall and broken down by homonym vs polysemy."""
    buckets: Dict[str, List[Dict[str, float]]] = {
        "overall": [],
        "homonym": [],
        "polysemy": [],
    }

    for preds, rec in zip(predictions, records):
        item_scores = score_single_ls_item(preds, rec.get("substitutes", []))
        if not item_scores:
            continue
        buckets["overall"].append(item_scores)
        cat = rec.get("category", "unknown")
        if cat in buckets:
            buckets[cat].append(item_scores)

    summary: Dict[str, object] = {}
    for key, rows in buckets.items():
        if not rows:
            summary[key] = {"n": 0}
            continue
        summary[key] = {
            "n": len(rows),
            **{
                metric: round(sum(r[metric] for r in rows) / len(rows), 4)
                for metric in ("best", "oot", "P@1", "P@3", "MRR")
            },
        }
    return summary
