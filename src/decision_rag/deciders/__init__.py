"""Model backends. ``make`` maps a CLI name to an instance."""

from __future__ import annotations

from decision_rag.deciders.base import Decider, PassageScorer


def make(name: str, **kwargs) -> Decider | PassageScorer:
    if name in ("mminilm", "bge-m3"):
        from decision_rag.deciders.cross_encoder import CrossEncoderScorer

        return CrossEncoderScorer(name)
    if name in ("nemotron-8b", "d1-2b", "d1-600m"):
        from decision_rag.deciders.system_one import SystemOneDecider

        return SystemOneDecider(name, **kwargs)
    if name == "gemini-decision-2":
        from decision_rag.deciders.gemini import GeminiDecider

        return GeminiDecider(name)
    raise ValueError(f"Unknown model: {name}")


__all__ = ["Decider", "PassageScorer", "make"]
