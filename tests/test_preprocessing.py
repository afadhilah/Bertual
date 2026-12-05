"""Unit tests for preprocessing, tokenization, and position-based subtoken alignment."""

from __future__ import annotations

import unittest

from nlp_engine.preprocessing.alignment import align_target_to_subtokens
from nlp_engine.preprocessing.normalizer import normalize_text
from nlp_engine.preprocessing.tokenizer import tokenize_words


class _DummySlowTokenizer:
    """Deterministic subword tokenizer stub (simulates WordPiece splitting)."""

    is_fast = False
    unk_token = "[UNK]"

    def tokenize(self, word: str):
        lw = word.lower()
        if lw == "menyelesaikan":
            return ["menye", "##lesai", "##kan"]
        if lw == "memiliki":
            return ["me", "##miliki"]
        return [lw]


class TestPreprocessing(unittest.TestCase):
    def test_normalize_text_preserves_meaning(self) -> None:
        raw = "  Saya\u00a0bisa  \u201cmenyelesaikan\u201d   pekerjaan ini.  "
        self.assertEqual(normalize_text(raw), 'Saya bisa "menyelesaikan" pekerjaan ini.')

    def test_tokenize_keeps_reduplication(self) -> None:
        tokens = tokenize_words("Daun-daun kering mulai gugur.")
        self.assertEqual(tokens, ["Daun-daun", "kering", "mulai", "gugur", "."])

    def test_alignment_handles_duplicate_target_word(self) -> None:
        tok = _DummySlowTokenizer()
        sentence = "Saya bisa lari cepat karena ular itu memiliki bisa."

        # First "bisa" at token index 1
        aligned_first = align_target_to_subtokens(
            sentence, target_index=1, tokenizer=tok, expected_target_word="bisa"
        )
        # Second "bisa" at token index 8 ("memiliki" splits into 2 subtokens)
        aligned_second = align_target_to_subtokens(
            sentence, target_index=8, tokenizer=tok, expected_target_word="bisa"
        )

        self.assertEqual(aligned_first.subtoken_span, (2, 3))
        self.assertEqual(aligned_second.subtoken_span, (10, 11))
        self.assertNotEqual(aligned_first.subtoken_span, aligned_second.subtoken_span)

    def test_alignment_handles_multi_subtoken_affixed_word(self) -> None:
        tok = _DummySlowTokenizer()
        sentence = "Saya bisa menyelesaikan pekerjaan ini."
        aligned = align_target_to_subtokens(
            sentence, target_index=2, tokenizer=tok, expected_target_word="menyelesaikan"
        )
        self.assertEqual(aligned.subtoken_span, (3, 6))
        self.assertEqual(aligned.subtokens, ["menye", "##lesai", "##kan"])

    def test_alignment_rejects_mismatched_target(self) -> None:
        tok = _DummySlowTokenizer()
        with self.assertRaises(ValueError):
            align_target_to_subtokens(
                "Saya bisa berlari.", target_index=0, tokenizer=tok, expected_target_word="bisa"
            )


if __name__ == "__main__":
    unittest.main()
