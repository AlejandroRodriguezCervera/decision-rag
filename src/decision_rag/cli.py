"""Command line: ``decision-rag run`` and ``decision-rag report``."""

from __future__ import annotations

import argparse
from pathlib import Path

from decision_rag.data import load_examples
from decision_rag.run import TASKS, run

ROOT = Path(__file__).resolve().parents[2]
CORPORA = {"boe": "boe.jsonl", "wikipedia": "wikipedia_es.jsonl"}


def main() -> None:
    ap = argparse.ArgumentParser(prog="decision-rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="score a corpus with a model (resumable)")
    r.add_argument("--model", required=True)
    r.add_argument("--task", choices=TASKS, required=True)
    r.add_argument("--corpus", choices=CORPORA, required=True)
    r.add_argument("--limit", type=int, help="only the first N questions")
    r.add_argument("--max-seconds", type=float)
    sub.add_parser("report", help="compute metrics, tables and figures from the raw scores")
    args = ap.parse_args()

    if args.cmd == "report":
        from decision_rag.report import build

        build(ROOT)
        return
    examples = load_examples(ROOT / "data" / CORPORA[args.corpus])[: args.limit]
    out = ROOT / "results" / "raw" / f"{args.corpus}.{args.task}.{args.model}.jsonl"
    n = run(args.model, args.task, examples, out, args.max_seconds)
    print(f"{out.name}: {n} new rows")


if __name__ == "__main__":
    main()
