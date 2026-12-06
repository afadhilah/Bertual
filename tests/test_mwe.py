"""Unit tests for WSD-gated Indonesian MWE substitution (2 words -> 1 word)."""

from __future__ import annotations

import unittest

from nlp_engine.morphology.mwe_substitutor import IndonesianMWESubstitutor


class TestMWESubstitutor(unittest.TestCase):
    def setUp(self) -> None:
        self.mwe = IndonesianMWESubstitutor()

    def test_memiliki_bisa_triggers_berbisa_only_for_venom_sense(self) -> None:
        tokens = ["Saya", "bisa", "lari", "cepat", "karena", "ular", "itu", "memiliki", "bisa", "."]
        # Venom sense (bisa_02) -> proposes "berbisa" spanning [7, 9)
        sugs = self.mwe.suggest(tokens, target_index=8, predicted_sense="bisa_02")
        self.assertEqual(len(sugs), 1)
        self.assertEqual(sugs[0].original_phrase, "memiliki bisa")
        self.assertEqual(sugs[0].replacement, "berbisa")
        self.assertEqual((sugs[0].span_start, sugs[0].span_end), (7, 9))

        # Wrong sense (bisa_01) -> blocked by WSD gate!
        self.assertEqual(self.mwe.suggest(tokens, target_index=8, predicted_sense="bisa_01"), [])

    def test_memberi_tahu_gated_by_know_sense_not_tofu_sense(self) -> None:
        tokens = ["Ibu", "memberi", "tahu", "adik", "."]
        sugs_know = self.mwe.suggest(tokens, target_index=2, predicted_sense="tahu_01")
        self.assertIn("memberitahu", [s.replacement for s in sugs_know])

        # Food sense (tahu_02) -> must NOT suggest "memberitahu"!
        sugs_food = self.mwe.suggest(tokens, target_index=2, predicted_sense="tahu_02")
        self.assertEqual(sugs_food, [])

    def test_preserves_sentence_start_capitalization(self) -> None:
        tokens = ["Memiliki", "hak", "pilih", "."]
        sugs = self.mwe.suggest(tokens, target_index=1, predicted_sense="hak_01")
        self.assertEqual(sugs[0].replacement, "Berhak")


if __name__ == "__main__":
    unittest.main()
