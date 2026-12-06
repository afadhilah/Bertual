"""WSD-gated Indonesian Multiword Expression (MWE) substitution (2 words -> 1 word).

Detects productive Indonesian verb/modifier + target-word spans (e.g.
"memiliki bisa" [bisa_02=racun] -> "berbisa", "memberi tahu" [tahu_01=mengerti] ->
"memberitahu" / "mengabarkan", "memiliki hak" [hak_01] -> "berhak") ONLY when the
predicted WSD sense matches the required sense.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass
class MWESuggestion:
    span_start: int  # inclusive token index
    span_end: int    # exclusive token index
    original_phrase: str
    replacement: str
    required_sense: str
    rule_name: str


# Mapping: (prev_word_set, target_word, required_sense_id) -> list of single-word replacements
_POSSESSION_VERBS = frozenset({"memiliki", "mempunyai", "punya", "mengandung"})
_GIVE_VERBS = frozenset({"memberi", "memberikan", "beri"})
_CLOSE_VERBS = frozenset({"tertutup", "ditutup", "menutup"})

_MWE_RULES: List[Tuple[frozenset, str, str, List[str], str]] = [
    (_POSSESSION_VERBS, "bisa", "bisa_02", ["berbisa"], "poss+bisa_02->berbisa"),
    (_GIVE_VERBS, "tahu", "tahu_01", ["memberitahu", "mengabarkan"], "give+tahu_01->memberitahu"),
    (_POSSESSION_VERBS, "hak", "hak_01", ["berhak"], "poss+hak_01->berhak"),
    (_POSSESSION_VERBS, "bunga", "bunga_01", ["berbunga"], "poss+bunga_01->berbunga"),
    (_POSSESSION_VERBS, "akar", "akar_01", ["berakar"], "poss+akar_01->berakar"),
    (_POSSESSION_VERBS, "kepala", "kepala_01", ["berkepala"], "poss+kepala_01->berkepala"),
    (_POSSESSION_VERBS, "kaki", "kaki_01", ["berkaki"], "poss+kaki_01->berkaki"),
    (_POSSESSION_VERBS, "jarak", "jarak_01", ["berjarak"], "poss+jarak_01->berjarak"),
    (_POSSESSION_VERBS, "mental", "mental_01", ["bermental"], "poss+mental_01->bermental"),
    (_CLOSE_VERBS, "rapat", "rapat_02", ["kedap", "tersegel"], "close+rapat_02->kedap"),
    (frozenset({"mengikuti", "hadir"}), "rapat", "rapat_01", ["berapat"], "attend+rapat_01->berapat"),
    (frozenset({"tidak", "tak"}), "tahu", "tahu_01", ["bingung", "awam"], "neg+tahu_01->awam"),
    (frozenset({"tidak", "tak"}), "bisa", "bisa_01", ["gagal"], "neg+bisa_01->gagal"),
]


class IndonesianMWESubstitutor:
    """Proposes WSD-gated 2-word -> 1-word MWE substitutions around a target token."""

    def suggest(
        self,
        tokens: Sequence[str],
        target_index: int,
        predicted_sense: Optional[str],
    ) -> List[MWESuggestion]:
        if not predicted_sense or target_index <= 0 or target_index >= len(tokens):
            return []

        prev_tok = tokens[target_index - 1]
        targ_tok = tokens[target_index]
        prev_low = prev_tok.lower()
        targ_low = targ_tok.lower()

        suggestions: List[MWESuggestion] = []
        for prev_set, req_target, req_sense, replacements, rule_name in _MWE_RULES:
            if targ_low == req_target and predicted_sense == req_sense and prev_low in prev_set:
                orig_phrase = f"{prev_tok} {targ_tok}"
                for rep in replacements:
                    surface = rep[0].upper() + rep[1:] if prev_tok[0].isupper() else rep
                    suggestions.append(
                        MWESuggestion(
                            span_start=target_index - 1,
                            span_end=target_index + 1,
                            original_phrase=orig_phrase,
                            replacement=surface,
                            required_sense=req_sense,
                            rule_name=rule_name,
                        )
                    )
        return suggestions
