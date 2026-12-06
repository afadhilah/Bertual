"""Unit tests for Indonesian morphological re-inflection module."""

from __future__ import annotations

import unittest

from nlp_engine.morphology.inflector import IndonesianInflector, apply_men_prefix


class TestMorphology(unittest.TestCase):
    def setUp(self) -> None:
        self.inflector = IndonesianInflector()

    def test_men_prefix_ktsp_assimilation(self) -> None:
        self.assertEqual(apply_men_prefix("tuntas"), "menuntas")
        self.assertEqual(apply_men_prefix("pukul"), "memukul")
        self.assertEqual(apply_men_prefix("sapu"), "menyapu")
        self.assertEqual(apply_men_prefix("kirim"), "mengirim")
        self.assertEqual(apply_men_prefix("baca"), "membaca")
        self.assertEqual(apply_men_prefix("ambil"), "mengambil")

    def test_circumfix_men_kan_example_from_blueprint(self) -> None:
        # Blueprint §5.E example: target "menyelesaikan" + lemma "tuntas" -> "menuntaskan"
        res = self.inflector.reinflect_detailed("tuntas", "menyelesaikan")
        self.assertEqual(res.surface, "menuntaskan")
        self.assertEqual(res.status, "applied")

    def test_passive_di_and_reduplication(self) -> None:
        self.assertEqual(self.inflector.reinflect("tulis", "dikarang"), "ditulis")
        self.assertEqual(self.inflector.reinflect("helai", "daun-daun"), "helai-helai")

    def test_preserves_capitalization_and_root_word_guards(self) -> None:
        # Root words like "mental", "beruang", "teras" must NOT be mistaken for affixed words
        self.assertEqual(self.inflector.reinflect("kaya", "beruang"), "kaya")
        self.assertEqual(self.inflector.reinflect("jiwa", "mental"), "jiwa")
        self.assertEqual(self.inflector.reinflect("serambi", "Teras"), "Serambi")

    def test_already_prefixed_candidate_not_double_prefixed(self) -> None:
        self.assertEqual(self.inflector.reinflect("menelaah", "membaca"), "menelaah")


if __name__ == "__main__":
    unittest.main()
