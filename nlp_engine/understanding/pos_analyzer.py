"""POS analyzer interface using Stanza UPOS (Phase 5 implementation target)."""

from __future__ import annotations

from typing import List, Optional


class StanzaPOSAnalyzer:
    """Wrapper around Stanza Indonesian UPOS tagger (lazy-loaded)."""

    def __init__(self, lang: str = "id") -> None:
        self.lang = lang
        self._pipeline = None

    def tag_target(self, tokens: List[str], target_index: int) -> Optional[str]:
        raise NotImplementedError(
            "StanzaPOSAnalyzer requires `stanza` and will be evaluated in Phase 5."
        )
