"""Unit tests for inter-annotator agreement metrics (WSD & LS)."""

from __future__ import annotations

import unittest

from research.annotation.compute_agreement import (
    cohens_kappa,
    compute_wsd_report,
    krippendorff_alpha_nominal,
    pairwise_jaccard_overlap,
)


class TestAgreement(unittest.TestCase):
    def test_cohens_kappa_perfect_and_partial(self) -> None:
        a = ["bisa.1", "bisa.2", "bisa.1", "bisa.2"]
        b = ["bisa.1", "bisa.2", "bisa.1", "bisa.2"]
        self.assertAlmostEqual(cohens_kappa(a, b), 1.0, places=6)

        c = ["bisa.1", "bisa.2", "bisa.2", "bisa.2"]
        k = cohens_kappa(a, c)
        self.assertGreater(k, 0.0)
        self.assertLess(k, 1.0)

    def test_krippendorff_alpha_handles_missing(self) -> None:
        ratings = [
            ["bisa.1", "bisa.1", "bisa.1"],
            ["bisa.2", "bisa.2", None],
            ["bisa.1", "bisa.1", "bisa.1"],
            ["bisa.2", "bisa.2", "bisa.2"],
        ]
        self.assertAlmostEqual(krippendorff_alpha_nominal(ratings), 1.0, places=6)

    def test_pairwise_jaccard_overlap(self) -> None:
        ann1 = [["mampu", "dapat"], ["racun"], []]
        ann2 = [["mampu", "sanggup"], ["racun"], []]
        # Item 1: 1/3, Item 2: 1.0, Item 3: 1.0 (both abstain/empty)
        expected = ((1.0 / 3.0) + 1.0 + 1.0) / 3.0
        self.assertAlmostEqual(pairwise_jaccard_overlap(ann1, ann2), expected, places=6)

    def test_wsd_report_breakdown(self) -> None:
        rec_a = {
            "1": {"id": "1", "target_word": "bisa", "category": "homonym", "sense_id": "bisa.1"},
            "2": {"id": "2", "target_word": "bisa", "category": "homonym", "sense_id": "bisa.2"},
            "3": {"id": "3", "target_word": "kepala", "category": "polysemy", "sense_id": "kepala.1"},
            "4": {"id": "4", "target_word": "kepala", "category": "polysemy", "sense_id": "kepala.2"},
        }
        rec_b = dict(rec_a)
        report = compute_wsd_report(rec_a, rec_b)
        self.assertEqual(report["n_shared"], 4)
        self.assertEqual(report["overall_cohens_kappa"], 1.0)
        self.assertIn("homonym", report["per_category"])
        self.assertIn("polysemy", report["per_category"])


if __name__ == "__main__":
    unittest.main()
