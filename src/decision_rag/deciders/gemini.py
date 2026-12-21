"""Gemini Decision 2 through the Decisions API (needs ``GEMINI_API_KEY``).

Only public text should be sent through a free-tier key: Google may use it for training.
"""

from __future__ import annotations

import json
import time

from tenacity import retry, stop_after_attempt, wait_exponential_jitter

from decision_rag.deciders.base import Decision, parse_answer


class GeminiDecider:
    def __init__(self, name: str) -> None:
        from google import genai  # optional dependency: pip install decision-rag[gemini]

        self.name = name
        self.client = genai.Client(http_options={"api_version": "v1beta"})

    @retry(stop=stop_after_attempt(6), wait=wait_exponential_jitter(initial=2, max=60))
    def decide(self, request: dict) -> Decision:
        t0 = time.perf_counter()
        result = self.client.decisions.create(
            model=self.name,
            input=json.dumps(request["state"], ensure_ascii=False),
            questions=request["questions"],
        )
        ms = (time.perf_counter() - t0) * 1000
        (answer,) = result.answers.values()
        fields = answer if isinstance(answer, dict) else answer.model_dump(exclude_none=True)
        return Decision(parse_answer(fields), result.usage.total_input_tokens, ms)
