"""OpenAI provider -- the alternative path for reviewers without an
Anthropic key. Deliberately the thinnest of the three adapters: no
provider-specific features are load-bearing for correctness, so there's
nothing here beyond mapping our request/response shape onto theirs.
"""

from __future__ import annotations

from tgpp_rag.generation.providers.base import LLMProvider, LLMResult, LLMUsage, ProviderError
from tgpp_rag.settings import LLMSettings


class OpenAIProvider(LLMProvider):
    def __init__(self, settings: LLMSettings, api_key: str | None) -> None:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - exercised only without the extra installed
            raise ProviderError(
                "the 'openai' package is required for TGPP_LLM__PROVIDER=openai; "
                "install with `uv pip install -e '.[openai]'`"
            ) from exc
        self.settings = settings
        self._openai = openai
        self.client = openai.OpenAI(api_key=api_key, timeout=settings.request_timeout_s)

    def complete(self, *, system: str, user: str, max_tokens: int) -> LLMResult:
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
        except self._openai.APIError as exc:
            raise ProviderError(f"OpenAI API error: {exc}") from exc

        choice = response.choices[0]
        usage = response.usage
        return LLMResult(
            text=choice.message.content or "",
            model=response.model,
            stop_reason=choice.finish_reason or "unknown",
            usage=LLMUsage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
        )
