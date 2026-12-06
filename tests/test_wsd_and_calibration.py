"""Unit tests for Phase 5 WSD bi-encoder, calibration, risk-coverage, and LS07 metrics."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from nlp_engine.decision.calibration import (
    TemperatureScaler,
    compute_risk_coverage,
    expected_calibration_error,
)
from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier
from research.evaluation.ls_metrics import aggregate_ls_metrics, score_single_ls_item


class TestWSDAndCalibration(unittest.TestCase):
    def test_gloss_biencoder_fit_predict_and_save_load(self) -> None:
        inv = {
            "bisa": [
                {"sense_id": "bisa_01", "upos": "AUX", "gloss": "mampu"},
                {"sense_id": "bisa_02", "upos": "NOUN", "gloss": "racun"},
            ]
        }
        gloss_vecs = {
            "bisa_01": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "bisa_02": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        }
        embs = np.array(
            [
                [0.95, 0.05, 0.0, 0.0],
                [0.90, 0.10, 0.0, 0.0],
                [0.05, 0.95, 0.0, 0.0],
                [0.10, 0.90, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        targets = ["bisa", "bisa", "bisa", "bisa"]
        labels = ["bisa_01", "bisa_01", "bisa_02", "bisa_02"]

        clf = GlossWSDClassifier(
            senses_inventory=inv, gloss_vectors=gloss_vecs, input_dim=4, proj_dim=4
        )
        losses = clf.fit(embs, targets, labels, epochs=15, batch_size=2, seed=42)
        self.assertEqual(len(losses), 15)

        pred = clf.predict_from_vector("bisa", np.array([0.99, 0.01, 0.0, 0.0], dtype=np.float32))
        self.assertEqual(pred.sense_id, "bisa_01")
        self.assertGreater(pred.confidence, 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "wsd.pt"
            clf.save(ckpt)
            reloaded = GlossWSDClassifier.load(ckpt, senses_inventory=inv)
            pred2 = reloaded.predict_from_vector("bisa", np.array([0.01, 0.99, 0.0, 0.0], dtype=np.float32))
            self.assertEqual(pred2.sense_id, "bisa_02")

    def test_temperature_scaling_ece_and_risk_coverage(self) -> None:
        logits = [
            np.array([5.0, -5.0]),
            np.array([-5.0, 5.0]),
            np.array([4.0, -4.0]),
            np.array([1.0, 0.8]),  # low confidence, wrong
        ]
        gold = [0, 1, 0, 1]
        scaler = TemperatureScaler()
        t = scaler.fit(logits, gold)
        self.assertGreater(t, 0.1)

        ece = expected_calibration_error([0.9, 0.9, 0.5], [True, True, False], n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

        rc = compute_risk_coverage([0.95, 0.9, 0.6, 0.4], [True, True, True, False], thresholds=[0.0, 0.7])
        self.assertEqual(rc[0]["coverage"], 1.0)
        self.assertEqual(rc[0]["selective_risk"], 0.25)
        self.assertEqual(rc[1]["coverage"], 0.5)
        self.assertEqual(rc[1]["selective_risk"], 0.0)

    def test_ls07_metrics(self) -> None:
        gold = [{"word": "mampu", "votes": 3}, {"word": "dapat", "votes": 1}]
        s = score_single_ls_item(["mampu", "sanggup", "dapat"], gold)
        self.assertAlmostEqual(s["best"], 0.75, places=6)
        self.assertAlmostEqual(s["oot"], 1.0, places=6)
        self.assertEqual(s["P@1"], 1.0)
        self.assertEqual(s["MRR"], 1.0)

        agg = aggregate_ls_metrics(
            [["mampu"], ["racun"]],
            [
                {"category": "homonym", "substitutes": gold},
                {"category": "polysemy", "substitutes": [{"word": "racun", "votes": 2}]},
            ],
        )
        self.assertEqual(agg["overall"]["n"], 2)
        self.assertEqual(agg["homonym"]["P@1"], 1.0)
        self.assertEqual(agg["polysemy"]["P@1"], 1.0)


if __name__ == "__main__":
    unittest.main()
