"""The top-level question-answering pipeline: retrieve -> generate -> verify.

This module exists so the FastAPI route, the CLI, and the eval harness all
call exactly one function and get identical behaviour -- there is no
"the API does it slightly differently than the eval script" drift, because
there is only one place this logic is written.

The retrieval sufficiency gate short-circuits generation entirely when
evidence is weak: no draft is generated, no tokens are spent, and the
answer comes back as an abstention whose reason names the retrieval
failure specifically (see `retrieval/pipeline.py`'s sufficiency check),
rather than a generic "I don't know."
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tgpp_rag.domain.models import Answer
from tgpp_rag.generation.answerer import generate_draft
from tgpp_rag.generation.providers.base import LLMProvider
from tgpp_rag.generation.providers.factory import get_generation_provider, get_judge_provider
from tgpp_rag.index.store import ClauseStore
from tgpp_rag.logging import get_logger
from tgpp_rag.retrieval.pipeline import RetrievalResult, retrieve
from tgpp_rag.settings import Settings, get_settings
from tgpp_rag.verification.gate import abstain, verify_and_finalize

logger = get_logger(__name__)


class Stage:
    """Pipeline stage names, shared by the SSE progress events (service
    layer) and the eval harness's per-stage timing breakdown."""

    RETRIEVING = "retrieving"
    GENERATING = "generating"
    VERIFYING = "verifying"
    DONE = "done"


@dataclass
class QAResult:
    answer: Answer
    retrieval: RetrievalResult


def answer_question(
    question: str,
    *,
    settings: Settings | None = None,
    store: ClauseStore | None = None,
    provider: LLMProvider | None = None,
    judge_provider: LLMProvider | None = None,
    spec_id_override: list[str] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> QAResult:
    settings = settings or get_settings()
    provider = provider or get_generation_provider()
    judge_provider = judge_provider if judge_provider is not None else get_judge_provider()

    if on_stage:
        on_stage(Stage.RETRIEVING)
    retrieval = retrieve(
        question, settings=settings, store=store, spec_id_override=spec_id_override
    )

    if not retrieval.sufficient:
        answer = abstain(
            retrieval.insufficiency_reason or "insufficient evidence", retrieval.chunks
        )
        return QAResult(answer=answer, retrieval=retrieval)

    if on_stage:
        on_stage(Stage.GENERATING)
    draft = generate_draft(question, retrieval.chunks, provider=provider, settings=settings)

    if on_stage:
        on_stage(Stage.VERIFYING)
    answer = verify_and_finalize(draft, retrieval, judge_provider=judge_provider, settings=settings)
    return QAResult(answer=answer, retrieval=retrieval)
