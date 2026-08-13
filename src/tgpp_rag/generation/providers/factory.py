"""Builds the configured `LLMProvider` from settings.

This is the one place `TGPP_LLM__PROVIDER` is read -- everything downstream
just holds an `LLMProvider` and calls `.complete()`, unaware of which
backend answered.
"""

from __future__ import annotations

from functools import lru_cache

from tgpp_rag.generation.providers.base import LLMProvider
from tgpp_rag.settings import LLMProviderName, Settings, get_settings


def build_provider(settings: Settings) -> LLMProvider:
    match settings.llm.provider:
        case LLMProviderName.ANTHROPIC:
            from tgpp_rag.generation.providers.anthropic_provider import AnthropicProvider

            return AnthropicProvider(settings.llm, settings.anthropic_api_key)
        case LLMProviderName.OPENAI:
            from tgpp_rag.generation.providers.openai_provider import OpenAIProvider

            return OpenAIProvider(settings.llm, settings.openai_api_key)
        case LLMProviderName.OLLAMA:
            from tgpp_rag.generation.providers.ollama_provider import OllamaProvider

            return OllamaProvider(settings.llm)
    raise ValueError(f"unknown LLM provider: {settings.llm.provider}")


@lru_cache
def get_generation_provider() -> LLMProvider:
    return build_provider(get_settings())


@lru_cache
def get_judge_provider() -> LLMProvider | None:
    """The judge (verification L3) can run on a different model than the
    generator -- typically the same provider but cheaper, since its job is
    a narrow entailment check, not open-ended answer synthesis. Returns
    None when the judge is disabled so callers can skip straight past L3."""
    settings = get_settings()
    if not settings.verify.judge_enabled:
        return None
    judge_settings = settings.llm.model_copy(
        update={"model": settings.llm.judge_model or settings.llm.model}
    )
    return build_provider(settings.model_copy(update={"llm": judge_settings}))
