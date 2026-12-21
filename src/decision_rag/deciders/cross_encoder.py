"""Classic cross-encoder rerankers (the baselines)."""

from __future__ import annotations

import torch
from sentence_transformers import CrossEncoder

MODELS = {
    "mminilm": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "bge-m3": "BAAI/bge-reranker-v2-m3",
}


class CrossEncoderScorer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.model = CrossEncoder(MODELS[name], max_length=512)

    def score(self, question: str, passages: list[str]) -> tuple[list[float], int]:
        pairs = [(question, p) for p in passages]
        logits = self.model.predict(pairs, batch_size=32, activation_fn=torch.nn.Identity())
        enc = self.model.tokenizer(pairs, truncation=True, max_length=512)
        return [float(x) for x in logits], sum(len(ids) for ids in enc["input_ids"])
