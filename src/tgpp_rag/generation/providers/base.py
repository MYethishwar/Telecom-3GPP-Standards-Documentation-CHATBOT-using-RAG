"""The provider boundary every LLM call in the project goes through.

Nothing outside `generation/providers/` and `verification/judge.py` imports
an SDK directly. That's what makes "swap Claude for a local Ollama model"
a config change (`TGPP_LLM__PROVIDER=ollama`) rather than a code change --
and it's what lets the whole pipeline run with zero API keys configured,
which matters for a reviewer who wants to see it work before deciding
whether to hand over a key.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMUsage:
    input_tokens: int
    output_tokens: int


@dataclass
class LLMResult:
    text: str
    model: str
    stop_reason: str
    usage: LLMUsage
    refused: bool = False
    refusal_category: str | None = None


class ProviderError(RuntimeError):
    """Raised for provider-side failures the caller should treat as a
    generation failure, not a bug -- rate limits, timeouts, connection
    errors. Kept provider-agnostic so `generation/answerer.py` never has to
    import `anthropic.APIError` or `openai.APIError` directly."""


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, *, system: str, user: str, max_tokens: int) -> LLMResult:
        """Single-turn completion: no tool use, no streaming. The
        verification gate needs the whole answer before it can split it
        into claims, so there is nothing to gain from token streaming at
        this layer -- see the ADR on why the API streams *pipeline stage
        progress* to the client instead of raw generation tokens."""
        raise NotImplementedError
