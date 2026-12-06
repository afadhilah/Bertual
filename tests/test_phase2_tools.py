"""Unit tests for Phase 2 tools: sentence collector & JSONL <-> CSV annotation converter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from research.annotation.compute_agreement import compute_wsd_report, load_jsonl_by_id
from research.annotation.pilot_sheet_tools import (
    export_jsonl_to_csv,
    highlight_target_in_sentence,
    import_csv_to_jsonl,
)
from research.dataset.collect_sentences import collect_candidates, load_target_categories


class TestPhase2Tools(unittest.TestCase):
    def setUp(self) -> None:
        self.senses_path = Path("research/dataset/wsd/senses.jsonl")

    def test_collect_candidates_deduplicates_near_duplicates(self) -> None:
        cats = load_target_categories(self.senses_path)
        raw_texts = [
            (
                "Saya bisa menyelesaikan laporan penelitian ini sebelum sore hari. "
                "Saya bisa menyelesaikan laporan penelitian ini sebelum sore. "  # near-duplicate
                "Ular kobra besar itu memiliki bisa yang sangat mematikan sekali."
            )
        ]
        recs = collect_candidates(
            raw_texts=raw_texts,
            target_categories=cats,
            source="unit_test_src",
            license_name="CC-BY-4.0",
            max_per_word=5,
            only_words={"bisa"},
        )
        # Near-duplicate sentence should be filtered out, leaving 2 distinct sentences
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["target"], "bisa")
        self.assertEqual(recs[0]["target_index"], 1)
        self.assertEqual(recs[1]["target_index"], 5)

    def test_highlight_duplicate_target_marks_exact_position(self) -> None:
        sent = "Saya bisa lari cepat karena ular itu memiliki bisa."
        h1 = highlight_target_in_sentence(sent, 1)
        h2 = highlight_target_in_sentence(sent, 8)
        self.assertIn("Saya [[bisa]] lari", h1)
        self.assertIn("memiliki [[bisa]]", h2)
        self.assertNotIn("[[bisa]] lari", h2)

    def test_export_and_import_csv_roundtrip_and_agreement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = tmp_dir / "sheet_A1.csv"
            n_exp = export_jsonl_to_csv(
                input_jsonl=Path("research/dataset/wsd/pilot_sample.jsonl"),
                output_csv=csv_path,
                senses_path=self.senses_path,
                prefill_labels=True,
            )
            self.assertGreaterEqual(n_exp, 10)

            # Simulate annotator filling ls_substitutes on first row
            with csv_path.open("r", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["ls_substitutes"] = "dapat, mampu, sanggup"
            rows[0]["ls_multiword"] = ""
            with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            wsd_out = tmp_dir / "wsd_A1.jsonl"
            ls_out = tmp_dir / "ls_A1.jsonl"
            n_imp = import_csv_to_jsonl(
                input_csv=csv_path,
                annotator_id="A1",
                senses_path=self.senses_path,
                wsd_output=wsd_out,
                ls_output=ls_out,
            )
            self.assertEqual(n_imp, n_exp)

            # Verify compatibility with compute_agreement.py
            recs = load_jsonl_by_id(wsd_out)
            report = compute_wsd_report(recs, recs)
            self.assertEqual(report["overall_cohens_kappa"], 1.0)

            # Verify LS substitutes parsed cleanly
            first_ls = json.loads(ls_out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(first_ls["substitutes"], ["dapat", "mampu", "sanggup"])


if __name__ == "__main__":
    unittest.main()
