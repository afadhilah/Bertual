"""Indonesian morphological re-inflection module (Phase 6 implementation target)."""

from __future__ import annotations


class IndonesianInflector:
    """Placeholder interface for Phase 6 rule-based affixation (meN-, di-, -kan, -i)."""

    def reinflect(self, candidate_lemma: str, target_surface: str) -> str:
        # Phase 1-4 pass-through; full affixation rules added in Phase 6.
        return candidate_lemma
