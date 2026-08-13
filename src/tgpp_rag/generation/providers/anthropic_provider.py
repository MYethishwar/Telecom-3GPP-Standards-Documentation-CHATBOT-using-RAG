"""Claude provider.

Two things here are specific to Claude Opus 5, not boilerplate:

1. No `temperature` -- Opus 5 rejects non-default sampling parameters
   outright (400). Determinism-for-grounding comes from the prompt
   structure and the verification gate downstream, never from sampling.
2. Refusal fallback -- Opus 5's safety classifiers can decline a request
   outright (`stop_reason="refusal"`) before generating anything, and 3GPP
   security material (TS 33.501 key derivation, AKA, SUCI/SUPI handling) is
   exactly the kind of benign-but-adjacent content that occasionally trips
   them. Rather than surface that as a hard failure, this provider opts
   into the server-side fallback: a refusal is retried against
   `refusal_fallback_model` inside the same call.
"""

from __future__ import annotations

import anthropic

from tgpp_rag.generation.providers.base import LLMProvider, LLMResult, LLMUsage, ProviderError
from tgpp_rag.logging import get_logger
from tgpp_rag.settings import LLMSettings

logger = get_logger(__name__)

_FALLBACK_BETA = "server-side-fallback-2026-06-01"


class AnthropicProvider(LLMProvider):
    def __init__(self, settings: LLMSettings, api_key: str | None) -> None:
        self.settings = settings
        self.client = anthropic.Anthropic(api_key=api_key, timeout=settings.request_timeout_s)

    def complete(self, *, system: str, user: str, max_tokens: int) -> LLMResult:
        try:
            # mypy resolves the SDK's heavily-overloaded `.create()` against
            # its exact TypedDict param shapes (`BetaMessageParam`,
            # `BetaFallbackParam`, ...), which plain dict literals never
            # structurally satisfy even though they're exactly what the
            # SDK's own docs use at these call sites and what the API
            # accepts on the wire. The `type: ignore` is scoped to that
            # mismatch, not a blanket suppression.
            if self.settings.enable_refusal_fallback:
                response = self.client.beta.messages.create(  # type: ignore[call-overload]
                    model=self.settings.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_config={"effort": self.settings.effort},
                    betas=[_FALLBACK_BETA],
                    fallbacks=[{"model": self.settings.refusal_fallback_model}],
                )
            else:
                response = self.client.messages.create(  # type: ignore[call-overload]
                    model=self.settings.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_config={"effort": self.settings.effort},
                )
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Anthropic API error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"Anthropic connection error: {exc}") from exc

        text = "".join(block.text for block in response.content if block.type == "text")
        refused = response.stop_reason == "refusal"
        category = None
        if refused and response.stop_details is not None:
            category = response.stop_details.category
            logger.warning("Claude refused (category=%s) after fallback attempt", category)

        return LLMResult(
            text=text,
            model=response.model,
            stop_reason=response.stop_reason or "unknown",
            usage=LLMUsage(
                input_tokens=response.usage.input_tokens, output_tokens=response.usage.output_tokens
            ),
            refused=refused,
            refusal_category=category,
        )
