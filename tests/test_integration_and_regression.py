"""Phase 9 integration & regression tests locking key behaviors and experiment invariants."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.decision.abstention import AbstentionEngine
from nlp_engine.morphology.inflector import IndonesianInflector
from nlp_engine.morphology.mwe_substitutor import IndonesianMWESubstitutor
from nlp_engine.preprocessing.alignment import align_target_to_subtokens
from nlp_engine.understanding.wsd_gloss import GlossWSDClassifier, load_senses_inventory

ROOT = Path(__file__).resolve().parents[1]


class _StubTokenizer:
    is_fast = False
    unk_token = "[UNK]"

    def tokenize(self, word: str):
        return [word.lower()]


class TestIntegrationAndRegression(unittest.TestCase):
    def test_saved_wsd_checkpoint_loads_and_distinguishes_bisa(self) -> None:
        ckpt = ROOT / "model_artifacts/wsd_gloss_biencoder.pt"
        senses_inv = load_senses_inventory(ROOT / "research/dataset/wsd/senses.jsonl")
        self.assertTrue(ckpt.exists(), "Trained WSD checkpoint must exist")

        clf = GlossWSDClassifier.load(ckpt, senses_inventory=senses_inv)
        # Load cached IndoBERT embeddings for the first 'bisa' (bisa_02) and sixth 'bisa' (bisa_01)
        rows = [
            json.loads(l)
            for l in (ROOT / "research/dataset/wsd/bertual_wsd_silver.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        emb_cache = ROOT / f"model_artifacts/cache/emb_indobenchmark_indobert-base-p1_{len(rows)}.npz"
        self.assertTrue(emb_cache.exists())
        embs = np.load(emb_cache)["last4_avg"]

        idx_racun = next(i for i, r in enumerate(rows) if r["sense_id"] == "bisa_02")
        idx_mampu = next(i for i, r in enumerate(rows) if r["sense_id"] == "bisa_01")

        p_racun = clf.predict_from_vector("bisa", embs[idx_racun])
        p_mampu = clf.predict_from_vector("bisa", embs[idx_mampu])

        self.assertEqual(p_racun.sense_id, "bisa_02")
        self.assertEqual(p_mampu.sense_id, "bisa_01")
        self.assertGreater(p_racun.confidence, 0.7)
        self.assertGreater(p_mampu.confidence, 0.7)

    def test_duplicate_word_alignment_and_mwe_regression(self) -> None:
        tok = _StubTokenizer()
        sent = "Saya bisa lari cepat karena ular itu memiliki bisa."
        a1 = align_target_to_subtokens(sent, 1, tok, expected_target_word="bisa")
        a2 = align_target_to_subtokens(sent, 8, tok, expected_target_word="bisa")
        self.assertNotEqual(a1.subtoken_span, a2.subtoken_span)

        mwe = IndonesianMWESubstitutor()
        self.assertEqual(mwe.suggest(a2.tokens, 8, "bisa_02")[0].replacement, "berbisa")
        self.assertEqual(mwe.suggest(a1.tokens, 1, "bisa_01"), [])

    def test_morphology_regression_no_invalid_i_suffix(self) -> None:
        inf = IndonesianInflector()
        self.assertEqual(inf.reinflect("beranak", "memiliki"), "beranak")
        self.assertEqual(inf.reinflect("membawa", "memiliki"), "membawa")
        self.assertEqual(inf.reinflect("tuntas", "menyelesaikan"), "menuntaskan")

    def test_experiment_results_invariants_for_thesis_tables(self) -> None:
        rq1 = json.loads((ROOT / "research/experiments/results/rq1_probing_full.json").read_text(encoding="utf-8"))
        wsd = json.loads((ROOT / "research/experiments/results/wsd_phase5_report.json").read_text(encoding="utf-8"))
        ls = json.loads((ROOT / "research/experiments/results/path_b_and_ablation.json").read_text(encoding="utf-8"))

        # RQ1 invariant: homonym margin > polysemy margin
        s_last = rq1["strategies"]["last"]["summary"]
        self.assertGreater(s_last["homonym"]["mean_margin"], s_last["polysemy"]["mean_margin"])

        # RQ2 invariant: Path B (P) outperforms both B1 and Path A (B3)
        p_p1 = ls["P_path_b_full_hybrid"]["overall"]["P@1"]
        b1_p1 = ls["B1_dictionary"]["overall"]["P@1"]
        b3_p1 = ls["B3_path_a_no_wsd"]["overall"]["P@1"]
        self.assertGreater(p_p1, b1_p1)
        self.assertGreater(p_p1, b3_p1)

        # RQ3 invariant: Temperature scaling reduces ECE
        cal = wsd["calibration_rq3"]
        self.assertLess(cal["ece_after_calibration"], cal["ece_before_calibration"])


if __name__ == "__main__":
    unittest.main()
