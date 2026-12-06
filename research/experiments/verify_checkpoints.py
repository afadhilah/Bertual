"""Phase 1 technical verification: compare IndoBERT checkpoints & MLM head availability.

Usage:
    python research/experiments/verify_checkpoints.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nlp_engine.encoders.indobert_encoder import (
    DEFAULT_INDOBERT_MODEL,
    FALLBACK_MLM_MODEL,
    check_mlm_head,
)


def run_verification(models: List[str], output_path: Path) -> dict:
    results = {}
    for model_name in models:
        print(f"[INFO] Checking checkpoint: {model_name} ...")
        info = check_mlm_head(model_name)
        results[model_name] = info
        print(
            f"  -> has_trained_mlm_head={info['has_trained_mlm_head']}, "
            f"vocab_size={info['vocab_size']}, is_fast={info['is_fast_tokenizer']}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[INFO] Saved verification report to {output_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify IndoBERT checkpoints and MLM heads.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_INDOBERT_MODEL, FALLBACK_MLM_MODEL],
        help="Hugging Face model identifiers to verify.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research/experiments/results/checkpoint_verification.json"),
    )
    args = parser.parse_args()
    run_verification(args.models, args.output)


if __name__ == "__main__":
    main()
