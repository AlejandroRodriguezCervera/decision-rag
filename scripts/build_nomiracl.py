"""Freeze the Wikipedia benchmark from NoMIRACL (Spanish, test split, Apache-2.0).

Every passage was judged by a human annotator. Questions come in two groups: at least
one relevant passage, or none at all. Passage order is shuffled with a fixed seed
because the released files list relevant passages first.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decision_rag.data import Example, Passage, save_examples  # noqa: E402


def fetch(name: str) -> Path:
    return Path(hf_hub_download("miracl/nomiracl", f"data/spanish/{name}", repo_type="dataset"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-group", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with gzip.open(fetch("corpus.jsonl.gz"), "rt", encoding="utf-8") as fh:
        corpus = {d["docid"]: d for d in map(json.loads, fh)}

    examples = []
    for subset, kind in (("relevant", "answerable"), ("non_relevant", "no_relevant")):
        topics = dict(
            line.split("\t", 1)
            for line in fetch(f"topics/test.{subset}.tsv").read_text("utf-8").splitlines()
        )
        qrels: dict[str, dict[str, bool]] = defaultdict(dict)
        for line in fetch(f"qrels/test.{subset}.tsv").read_text("utf-8").splitlines():
            qid, _, doc, rel = line.split()
            qrels[qid][doc] = rel == "1"
        eligible = sorted(q for q in topics if len(qrels[q]) == 10)
        for qid in rng.sample(eligible, args.per_group):
            docs = sorted(qrels[qid])
            rng.shuffle(docs)
            passages = [
                Passage(d, corpus[d]["title"], corpus[d]["text"], qrels[qid][d]) for d in docs
            ]
            examples.append(
                Example(
                    id=f"nm-{qid}",
                    corpus="wikipedia",
                    kind=kind,
                    question=topics[qid].strip(),
                    passages=passages,
                    n_relevant=sum(p.relevant for p in passages),
                    group=qid,
                )
            )
    save_examples(ROOT / "data" / "wikipedia_es.jsonl", examples)
    rel = sum(e.n_relevant for e in examples)
    print(f"{len(examples)} questions, {rel} relevant passages")


if __name__ == "__main__":
    main()
