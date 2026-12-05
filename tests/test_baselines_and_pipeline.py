"""Unit tests for Baselines B1-B3, probing separability, and BertualPipeline (mocked)."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.decision.abstention import AbstentionEngine
from nlp_engine.pipeline import BertualPipeline, merge_candidates
from nlp_engine.preprocessing.alignment import align_target_to_subtokens
from nlp_engine.schemas import AlignedInput, Candidate
from research.baselines.b1_dictionary import DictionaryBaselineB1
from research.baselines.b2_static_embedding import StaticEmbeddingBaselineB2
from research.baselines.b3_contextual_ls import ContextualLSBaselineB3
from research.experiments.probing_rq1 import compute_sense_separability


class _MockTokenizer:
    is_fast = False
    unk_token = "[UNK]"

    def tokenize(self, word: str):
        return [word.lower()]


class _MockEncoder:
    """Lightweight encoder stub for fast offline unit tests."""

    mlm_model = None

    def __init__(self) -> None:
        self.tokenizer = _MockTokenizer()
        self._sense_vectors = {
            "bisa": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "mampu": np.array([0.98, 0.1, 0.0], dtype=np.float32),
            "dapat": np.array([0.95, 0.2, 0.0], dtype=np.float32),
            "sanggup": np.array([0.90, 0.3, 0.0], dtype=np.float32),
            "racun": np.array([0.0, 1.0, 0.0], dtype=np.float32),
            "toksin": np.array([0.05, 0.99, 0.0], dtype=np.float32),
        }

    def align(self, sentence: str, target_index: int, expected_target_word=None) -> AlignedInput:
        return align_target_to_subtokens(
            sentence, target_index, self.tokenizer, expected_target_word
        )

    def encode_target(self, aligned: AlignedInput, layer_strategy: str = "last") -> np.ndarray:
        # Simulate contextual shift: if "ular" appears in sentence, "bisa" shifts toward "racun"
        w = aligned.target_word.lower()
        if w == "bisa" and "ular" in aligned.normalized_sentence.lower():
            return np.array([0.02, 0.99, 0.0], dtype=np.float32)
        return self._sense_vectors.get(w, np.array([0.0, 0.0, 1.0], dtype=np.float32))


class TestBaselinesAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon_path = Path("research/dataset/lexicon_seed.json")
        self.dictionary = LexicalDictionary.from_json(self.lexicon_path)

    def test_b1_dictionary_returns_union_candidates(self) -> None:
        b1 = DictionaryBaselineB1(self.dictionary)
        cands = b1.predict("bisa", top_k=10)
        words = {c.word for c in cands}
        self.assertIn("mampu", words)
        self.assertIn("racun", words)

    def test_b2_static_embedding_ranks_nearest_neighbor(self) -> None:
        vecs = {
            "bisa": np.array([1.0, 0.0]),
            "mampu": np.array([0.95, 0.05]),
            "racun": np.array([0.1, 0.99]),
        }
        b2 = StaticEmbeddingBaselineB2(vecs)
        cands = b2.predict("bisa", top_k=2)
        self.assertEqual(cands[0].word, "mampu")

    def test_b3_contextual_ls_distinguishes_two_senses_of_bisa(self) -> None:
        encoder = _MockEncoder()
        b3 = ContextualLSBaselineB3(encoder=encoder, dictionary=self.dictionary, alpha=0.0, beta=1.0)

        out_mampu = b3.predict("Saya bisa menyelesaikan pekerjaan ini.", target_index=1)
        out_racun = b3.predict("Ular kobra itu memiliki bisa mematikan.", target_index=4)

        self.assertEqual(out_mampu.mode, "path_a")
        self.assertIn(out_mampu.recommendation, {"mampu", "dapat", "sanggup"})
        self.assertIn(out_racun.recommendation, {"racun", "toksin"})

    def test_merge_candidates_preserves_provenance(self) -> None:
        merged = merge_candidates(
            [Candidate(word="mampu", source="dictionary", raw_score=1.0)],
            [
                Candidate(word="mampu", source="mlm", raw_score=0.4),
                Candidate(word="harus", source="mlm", raw_score=0.3),
            ],
        )
        by_word = {c.word: c for c in merged}
        self.assertEqual(by_word["mampu"].source, "both")
        self.assertEqual(by_word["harus"].source, "mlm")

    def test_abstention_engine_two_types(self) -> None:
        engine = AbstentionEngine(sense_threshold=0.7, substitution_threshold=0.8)
        rec, abstained, atype = engine.decide([], sense_confidence=0.4)
        self.assertTrue(abstained)
        self.assertEqual(atype, "sense")
        self.assertIsNone(rec)

        low_cand = Candidate(word="x", source="mlm", scores={"total": 0.5})
        rec2, abstained2, atype2 = engine.decide([low_cand], sense_confidence=0.9)
        self.assertTrue(abstained2)
        self.assertEqual(atype2, "substitution")
        self.assertIsNone(rec2)

    def test_probing_separability_metrics(self) -> None:
        embs = np.array(
            [
                [1.0, 0.0],
                [0.98, 0.02],
                [0.95, 0.05],
                [0.0, 1.0],
                [0.02, 0.98],
                [0.05, 0.95],
            ],
            dtype=np.float32,
        )
        labels = ["bisa.1", "bisa.1", "bisa.1", "bisa.2", "bisa.2", "bisa.2"]
        res = compute_sense_separability(embs, labels)
        self.assertGreater(res["mean_intra_sense_cosine"], res["mean_inter_sense_cosine"])
        self.assertEqual(res["linear_probe_loo_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
