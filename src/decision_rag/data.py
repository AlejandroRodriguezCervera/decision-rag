"""Benchmark format shared by every corpus.

One line per question, with the candidate passages already retrieved. Freezing the
candidates means every model reranks exactly the same list, and that the benchmark
can be reproduced without rebuilding a search index.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    id: str
    title: str
    text: str
    relevant: bool

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Example:
    id: str
    corpus: str
    kind: str
    """``answerable``, ``out_of_scope``, ``gold_removed`` or ``no_relevant``."""
    question: str
    passages: list[Passage]
    n_relevant: int
    """Relevant passages that exist, whether or not they were retrieved."""
    law: str | None = None
    group: str = field(default="")
    """Questions derived from the same original share a group (used for CV folds)."""

    @property
    def supported(self) -> bool:
        """True when at least one retrieved passage answers the question."""
        return any(p.relevant for p in self.passages)


def load_examples(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    return [Example(**{**r, "passages": [Passage(**p) for p in r["passages"]]}) for r in rows]


def save_examples(path: Path, examples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")
