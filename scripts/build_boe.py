"""Freeze the BOE benchmark: hybrid-search candidates for every question.

Run it inside an environment where boe-legal-rag is installed and indexed
(https://github.com/AlejandroRodriguezCervera/boe-legal-rag):

    python scripts/build_boe.py --rag-dir ../boe-legal-rag
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from boe_rag.evaluation.run import load_questions  # noqa: E402
from boe_rag.retrieval.engine import SearchEngine  # noqa: E402
from out_of_scope import QUESTIONS  # noqa: E402

from decision_rag.data import Example, Passage, save_examples  # noqa: E402


def candidates(engine: SearchEngine, question: str, gold: set[str], n: int) -> list[Passage]:
    """Best chunk of each of the top ``n`` distinct articles, in first-stage order."""
    best: dict[str, Passage] = {}
    for hit in engine.search(question, k=60, mode="hybrid", rerank=False, n_candidates=60):
        c = hit.chunk
        if c.article_key not in best:
            best[c.article_key] = Passage(
                id=c.article_key, title=c.header, text=c.text, relevant=c.article_key in gold
            )
    return list(best.values())[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    (index_dir,) = (args.rag_dir / "data" / "index").glob("article_max_chars1500*")
    engine = SearchEngine.load(index_dir)
    examples = []
    for q in load_questions(args.rag_dir / "eval" / "questions.jsonl"):
        gold = set(q.gold_articles)
        pool = candidates(engine, q.question, gold, args.n + 1)
        common = {"corpus": "boe", "question": q.question, "group": q.id}
        examples.append(
            Example(
                id=q.id,
                kind="answerable" if q.answerable else "out_of_scope",
                passages=pool[: args.n],
                n_relevant=len(gold),
                law=q.law,
                **common,
            )
        )
        # Paired counterfactual: same question, but the article that answers it is gone
        # and the next candidate takes its place.
        if any(p.relevant for p in pool[: args.n]):
            examples.append(
                Example(
                    id=f"{q.id}-removed",
                    kind="gold_removed",
                    passages=[p for p in pool if not p.relevant][: args.n],
                    n_relevant=0,
                    law=q.law,
                    **common,
                )
            )
    for i, text in enumerate(QUESTIONS, start=11):
        examples.append(
            Example(
                id=f"oos{i}",
                corpus="boe",
                kind="out_of_scope",
                question=text,
                passages=candidates(engine, text, set(), args.n),
                n_relevant=0,
                group=f"oos{i}",
            )
        )
    save_examples(ROOT / "data" / "boe.jsonl", examples)
    kinds = [e.kind for e in examples]
    print({k: kinds.count(k) for k in sorted(set(kinds))})


if __name__ == "__main__":
    main()
