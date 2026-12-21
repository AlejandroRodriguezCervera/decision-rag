"""Interfaces. A scorer gives one relevance logit per passage; a decider answers
typed questions with probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Decision:
    probabilities: dict[str, float]
    """Option -> probability. Yes/no questions use the keys ``true`` and ``false``."""
    input_tokens: int
    latency_ms: float | None = None
    """Set by clients that retry, so waiting for a rate limit is not counted as latency."""


class PassageScorer(Protocol):
    name: str

    def score(self, question: str, passages: list[str]) -> tuple[list[float], int]:
        """Return (logits, input tokens)."""
        ...


class Decider(Protocol):
    name: str

    def decide(self, request: dict) -> Decision:
        """Answer the single question in ``request``."""
        ...


def parse_answer(answer: dict) -> dict[str, float]:
    """Normalise a System One answer to an option -> probability mapping."""
    if "noul" in answer:
        p = float(answer["noul"])
        return {"true": p, "false": 1.0 - p}
    return {k: float(v) for k, v in answer["probabilities"].items()}
