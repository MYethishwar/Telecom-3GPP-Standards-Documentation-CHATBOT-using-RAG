"""Ollama provider -- the fully offline, zero-API-key path.

Runs against a local Ollama daemon over its native `/api/chat` endpoint.
This is what makes it possible to demo the entire pipeline (retrieval,
generation, verification) with no external service and no cost, at the
price of weaker generation quality than a frontier model -- an explicit,
documented trade-off, not an oversight.
"""

from __future__ import annotations

import httpx

from tgpp_rag.generation.providers.base import LLMProvider, LLMResult, LLMUsage, ProviderError
from tgpp_rag.settings import LLMSettings


class OllamaProvider(LLMProvider):
    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings
        self.client = httpx.Client(
            base_url=settings.ollama_base_url, timeout=settings.ollama_request_timeout_s
        )

    def complete(self, *, system: str, user: str, max_tokens: int) -> LLMResult:
        try:
            resp = self.client.post(
                "/api/chat",
                json={
                    "model": self.settings.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    "stream": False,
                    "options": {"num_predict": max_tokens},
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Ollama request failed ({exc}); is `ollama serve` running and is "
                f"'{self.settings.model}' pulled?"
            ) from exc

        payload = resp.json()
        return LLMResult(
            text=payload.get("message", {}).get("content", ""),
            model=self.settings.model,
            stop_reason="end_turn" if payload.get("done") else "max_tokens",
            usage=LLMUsage(
                input_tokens=payload.get("prompt_eval_count", 0),
                output_tokens=payload.get("eval_count", 0),
            ),
        )
