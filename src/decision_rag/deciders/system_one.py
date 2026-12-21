"""Client for any server that speaks ``POST /v1/systemone``.

llama.cpp, vLLM, SGLang and ``transformers serve`` all expose it, so the same code
runs against a quantised model on a laptop or full precision on a GPU.
"""

from __future__ import annotations

import os

import httpx

from decision_rag.deciders.base import Decision, parse_answer


class SystemOneDecider:
    def __init__(self, name: str, base_url: str | None = None) -> None:
        self.name = name
        url = base_url or os.environ.get("SYSTEM_ONE_URL", "http://127.0.0.1:8080")
        self.client = httpx.Client(base_url=url, timeout=600, trust_env=False)

    def decide(self, request: dict) -> Decision:
        r = self.client.post("/v1/systemone", json={"model": self.name, **request})
        r.raise_for_status()
        body = r.json()
        (answer,) = body["answers"].values()
        return Decision(parse_answer(answer), body["usage"]["input_tokens"])
