"""Learned-matcher plug-in point (``assoc: learned``); see ``score.py`` for the contract."""

from countonce.merge.learned.score import CandidatePair, require_checkpoint, score_pairs

__all__ = ["CandidatePair", "require_checkpoint", "score_pairs"]
