"""Position-based target word to encoder subtoken alignment."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from nlp_engine.preprocessing.normalizer import normalize_text
from nlp_engine.preprocessing.tokenizer import tokenize_with_offsets
from nlp_engine.schemas import AlignedInput


def _fallback_align_by_word_pieces(
    tokens: List[str], target_index: int, tokenizer: Any
) -> Tuple[Tuple[int, int], List[str]]:
    """Fallback alignment for slow tokenizers without offset_mapping support.

    Assumes BERT-style single [CLS] token at index 0.
    """
    cursor = 1  # account for [CLS]
    target_span: Optional[Tuple[int, int]] = None
    target_subtokens: List[str] = []

    for idx, word in enumerate(tokens):
        pieces = tokenizer.tokenize(word)
        if not pieces:
            pieces = [getattr(tokenizer, "unk_token", "[UNK]")]
        start = cursor
        end = cursor + len(pieces)
        if idx == target_index:
            target_span = (start, end)
            target_subtokens = list(pieces)
            break
        cursor = end

    if target_span is None:
        raise ValueError(f"Failed to align target_index={target_index} in tokens.")
    return target_span, target_subtokens


def align_target_to_subtokens(
    sentence: str,
    target_index: int,
    tokenizer: Any,
    expected_target_word: Optional[str] = None,
) -> AlignedInput:
    """Align a target word (selected by word index, not string match) to subtoken indices.

    Handles duplicate occurrences in the same sentence, e.g.:
    'Saya bisa lari cepat karena ular itu memiliki bisa.'
    """
    normalized = normalize_text(sentence)
    spans = tokenize_with_offsets(normalized)
    tokens = [s.text for s in spans]

    if target_index < 0 or target_index >= len(spans):
        raise IndexError(
            f"target_index={target_index} out of range for sentence with {len(spans)} tokens."
        )

    target_span_char = spans[target_index]
    if expected_target_word is not None:
        if target_span_char.text.lower() != expected_target_word.lower():
            raise ValueError(
                f"Token at target_index={target_index} is '{target_span_char.text}', "
                f"expected '{expected_target_word}'."
            )

    subtoken_span: Optional[Tuple[int, int]] = None
    subtokens: List[str] = []

    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(
            normalized,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=True,
        )
        offsets = encoded["offset_mapping"]
        input_ids = encoded["input_ids"]
        matched_indices = [
            i
            for i, (s, e) in enumerate(offsets)
            if not (s == 0 and e == 0)
            and s < target_span_char.end
            and e > target_span_char.start
        ]
        if matched_indices:
            start_sub = matched_indices[0]
            end_sub = matched_indices[-1] + 1
            subtoken_span = (start_sub, end_sub)
            subtokens = tokenizer.convert_ids_to_tokens(input_ids[start_sub:end_sub])

    if subtoken_span is None:
        subtoken_span, subtokens = _fallback_align_by_word_pieces(
            tokens, target_index, tokenizer
        )

    return AlignedInput(
        sentence=sentence,
        normalized_sentence=normalized,
        tokens=tokens,
        target_index=target_index,
        target_word=target_span_char.text,
        subtoken_span=subtoken_span,
        subtokens=subtokens,
    )
