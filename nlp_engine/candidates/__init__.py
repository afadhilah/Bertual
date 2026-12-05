"""Candidate generation modules (dictionary/IndoWordNet and MLM)."""

from nlp_engine.candidates.lexical_dictionary import LexicalDictionary
from nlp_engine.candidates.mlm_generator import MLMGenerator

__all__ = ["LexicalDictionary", "MLMGenerator"]
