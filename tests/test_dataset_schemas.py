"""Unit tests validating dataset.md schemas for senses, WSD pilot, and LS pilot."""

from __future__ import annotations

import json
from pathlib import Path
import unittest


class TestDatasetSchemas(unittest.TestCase):
    def test_senses_jsonl_matches_dataset_md(self) -> None:
        path = Path("research/dataset/wsd/senses.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 100)
        homonyms = sum(1 for r in rows if r["category"] == "homonym")
        polysemes = sum(1 for r in rows if r["category"] == "polysemy")
        self.assertEqual(homonyms, 60)
        self.assertEqual(polysemes, 40)

        for r in rows:
            self.assertIn("target", r)
            self.assertGreaterEqual(len(r["senses"]), 2)
            for s in r["senses"]:
                self.assertTrue(s["sense_id"].startswith(f"{r['target']}_"))
                self.assertIn("upos", s)
                self.assertIn("gloss", s)
                self.assertGreaterEqual(len(s["examples"]), 2)

    def test_wsd_pilot_matches_dataset_md(self) -> None:
        path = Path("research/dataset/wsd/pilot_sample.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 10)
        required = {
            "id",
            "sentence",
            "target",
            "target_index",
            "sense_id",
            "pos_gold",
            "category",
            "source",
            "annotators",
            "adjudicated",
        }
        for r in rows:
            self.assertTrue(required.issubset(r.keys()))
            self.assertIn("_", r["sense_id"])

    def test_ls_pilot_matches_dataset_md(self) -> None:
        path = Path("research/dataset/ls/pilot_sample.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 5)
        required = {
            "id",
            "sentence",
            "target",
            "target_index",
            "sense_id",
            "pos_gold",
            "substitutes",
            "multiword_substitutes",
            "n_annotators",
            "source",
        }
        for r in rows:
            self.assertTrue(required.issubset(r.keys()))
            self.assertIsInstance(r["multiword_substitutes"], list)


if __name__ == "__main__":
    unittest.main()
