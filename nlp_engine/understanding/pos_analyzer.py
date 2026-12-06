"""POS analyzer using Stanza Indonesian UPOS tagger (lazy-loaded)."""

from __future__ import annotations

from typing import List, Optional


class StanzaPOSAnalyzer:
    """Wrapper around Stanza Indonesian UPOS tagger."""

    def __init__(self, lang: str = "id") -> None:
        self.lang = lang
        self._pipeline = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        import stanza  # type: ignore

        self._pipeline = stanza.Pipeline(
            self.lang,
            processors="tokenize,pos",
            tokenize_pretokenized=True,
            verbose=False,
        )

    def tag_tokens(self, tokens: List[str]) -> List[str]:
        self._ensure_loaded()
        doc = self._pipeline([tokens])
        words = [w.upos for sent in doc.sentences for w in sent.words]
        return words

    def tag_target(self, tokens: List[str], target_index: int) -> Optional[str]:
        tags = self.tag_tokens(tokens)
        if 0 <= target_index < len(tags):
            return tags[target_index]
        return None
