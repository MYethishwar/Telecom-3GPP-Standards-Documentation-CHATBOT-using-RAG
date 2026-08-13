"""Turns retrieved evidence into a cited draft answer.

"Draft" is the operative word: nothing returned from here is shown to a
user directly. The verification gate (`verification/gate.py`) always runs
next, checking every citation the model made against the actual chunk text
before any of this reaches an HTTP response.
"""

from __future__ import annotations

from dataclasses import dataclass

from tgpp_rag.domain.models import RetrievedChunk
from tgpp_rag.generation.prompts import SYSTEM_PROMPT, build_user_message
from tgpp_rag.generation.providers.base import LLMProvider, LLMResult
from tgpp_rag.logging import get_logger
from tgpp_rag.settings import Settings, get_settings

logger = get_logger(__name__)

ABSTAIN_PHRASES = (
    "does not contain enough information",
    "the provided material does not cover",
    "the evidence does not",
    "cannot be answered from the provided",
)


@dataclass
class DraftAnswer:
    text: str
    citation_map: dict[str, RetrievedChunk]  # "S1" -> chunk
    llm_result: LLMResult
    self_reported_abstain: bool


def generate_draft(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    provider: LLMProvider,
    settings: Settings | None = None,
) -> DraftAnswer:
    settings = settings or get_settings()
    user_message = build_user_message(question, chunks)

    result = provider.complete(
        system=SYSTEM_PROMPT, user=user_message, max_tokens=settings.llm.max_output_tokens
    )

    if result.refused:
        logger.warning(
            "generation refused (category=%s); treating as abstain", result.refusal_category
        )
        return DraftAnswer(text="", citation_map={}, llm_result=result, self_reported_abstain=True)

    citation_map = {f"S{i}": rc for i, rc in enumerate(chunks, start=1)}
    self_reported_abstain = any(phrase in result.text.lower() for phrase in ABSTAIN_PHRASES)

    return DraftAnswer(
        text=result.text,
        citation_map=citation_map,
        llm_result=result,
        self_reported_abstain=self_reported_abstain,
    )
