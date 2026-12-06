"""Unified BERTual pipeline supporting Path A (LS only) and Path B (LS + WSD + Morph + Abstain)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.candidates.mlm_generator import MLMGenerator
from nlp_engine.decision.abstention import AbstentionEngine
from nlp_engine.morphology.inflector import IndonesianInflector
from nlp_engine.ranking.contextual_ranker import ContextualRanker
from nlp_engine.schemas import Candidate, PipelineOutput


def merge_candidates(
    dict_candidates: List[Candidate],
    mlm_candidates: List[Candidate],
) -> List[Candidate]:
    """Merge dictionary and MLM candidates while preserving source provenance."""
    merged: Dict[str, Candidate] = {}
    for cand in dict_candidates:
        merged[cand.word.lower()] = Candidate(
            word=cand.word, source="dictionary", raw_score=cand.raw_score
        )
    for cand in mlm_candidates:
        key = cand.word.lower()
        if key in merged:
            merged[key].source = "both"
            merged[key].raw_score = max(merged[key].raw_score, cand.raw_score)
        else:
            merged[key] = Candidate(
                word=cand.word, source="mlm", raw_score=cand.raw_score
            )
    return list(merged.values())


class BertualPipeline:
    """Runs Path A (pure contextual LS) or Path B (WSD-guided LS + morphology + abstention)."""

    def __init__(
        self,
        encoder: Any,
        dictionary: Optional[LexicalDictionary] = None,
        mlm_generator: Optional[MLMGenerator] = None,
        ranker: Optional[ContextualRanker] = None,
        wsd_classifier: Optional[Any] = None,
        pos_analyzer: Optional[Any] = None,
        inflector: Optional[IndonesianInflector] = None,
        abstention: Optional[AbstentionEngine] = None,
        use_mlm_in_path_b: bool = True,
    ) -> None:
        self.encoder = encoder
        self.dictionary = dictionary
        self.mlm_generator = mlm_generator
        self.ranker = ranker or ContextualRanker(encoder=encoder)
        self.wsd_classifier = wsd_classifier
        self.pos_analyzer = pos_analyzer
        self.inflector = inflector or IndonesianInflector()
        self.abstention = abstention or AbstentionEngine()
        self.use_mlm_in_path_b = use_mlm_in_path_b

    def run(
        self,
        sentence: str,
        target_index: int,
        mode: str = "path_a",
        top_k_mlm: int = 15,
    ) -> PipelineOutput:
        if mode not in {"path_a", "path_b"}:
            raise ValueError("mode must be 'path_a' or 'path_b'.")

        aligned = self.encoder.align(sentence, target_index)
        predicted_sense: Optional[str] = None
        sense_confidence: Optional[float] = None
        upos: Optional[str] = None

        if self.pos_analyzer is not None:
            upos = self.pos_analyzer.tag_target(aligned.tokens, aligned.target_index)

        wsd_scores: Optional[Dict[str, float]] = None

        if mode == "path_b":
            if self.wsd_classifier is None:
                raise RuntimeError("Path B requires a WSD classifier.")
            wsd_pred = self.wsd_classifier.predict(aligned)
            predicted_sense = wsd_pred.sense_id
            sense_confidence = wsd_pred.confidence

            # Early abstain-sense if word is outside inventory or confidence < threshold
            if predicted_sense is None or sense_confidence < self.abstention.sense_threshold:
                return PipelineOutput(
                    mode=mode,
                    sentence=aligned.normalized_sentence,
                    target_word=aligned.target_word,
                    target_index=aligned.target_index,
                    predicted_sense=predicted_sense,
                    sense_confidence=sense_confidence,
                    upos=upos,
                    candidates=[],
                    recommendation=None,
                    abstained=True,
                    abstain_type="sense",
                )

            # Derive UPOS from sense inventory if POS analyzer not used
            if upos is None and hasattr(self.wsd_classifier, "senses_inventory"):
                for s in self.wsd_classifier.senses_inventory.get(aligned.target_word.lower(), []):
                    if s["sense_id"] == predicted_sense:
                        upos = s.get("upos")
                        break

        dict_cands = (
            self.dictionary.get_candidates(
                aligned.target_word,
                sense_id=predicted_sense if mode == "path_b" else None,
            )
            if self.dictionary is not None
            else []
        )

        # In Path B, assign S_wsd=1.0 to sense-aligned dictionary synonyms and 0.0 to unfiltered MLM fillers
        if mode == "path_b":
            wsd_scores = {c.word.lower(): 1.0 for c in dict_cands}

        mlm_cands = (
            self.mlm_generator.generate(aligned, top_k=top_k_mlm)
            if (self.mlm_generator is not None and (mode == "path_a" or self.use_mlm_in_path_b))
            else []
        )
        candidates = merge_candidates(dict_cands, mlm_cands)

        for cand in candidates:
            cand.inflected_word = self.inflector.reinflect(cand.word, aligned.target_word)

        ranked = self.ranker.rank(aligned, candidates, wsd_scores=wsd_scores)
        recommendation, abstained, abstain_type = self.abstention.decide(
            ranked, sense_confidence=sense_confidence if mode == "path_b" else None
        )

        return PipelineOutput(
            mode=mode,
            sentence=aligned.normalized_sentence,
            target_word=aligned.target_word,
            target_index=aligned.target_index,
            predicted_sense=predicted_sense,
            sense_confidence=sense_confidence,
            upos=upos,
            candidates=ranked,
            recommendation=recommendation,
            abstained=abstained,
            abstain_type=abstain_type,
        )
