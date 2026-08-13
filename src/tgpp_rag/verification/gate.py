"""The verification gate: aggregates all three layers into a final `Answer`.

This is where "minimal to near-zero hallucination" actually gets enforced,
not just aimed for. The policy is simple and absolute: a claim that isn't
SUPPORTED after mechanical + entailment (+ optional judge) checking is
removed from the answer text before it ever reaches a caller. There is no
"probably fine, ship it" path -- an answer with zero surviving claims comes
back as an explicit abstention, and an answer with some claims stripped
comes back marked PARTIAL rather than silently edited, so the caller (and
the eval harness) can always tell the difference between "fully grounded"
and "grounded, minus what we couldn't verify."
"""

from __future__ import annotations

from tgpp_rag.domain.models import (
    Answer,
    AnswerStatus,
    Citation,
    Claim,
    ClaimVerdict,
    RetrievedChunk,
)
from tgpp_rag.generation.answerer import DraftAnswer
from tgpp_rag.generation.providers.base import LLMProvider
from tgpp_rag.index.embeddings import get_entailment_scorer
from tgpp_rag.logging import get_logger
from tgpp_rag.retrieval.pipeline import RetrievalResult
from tgpp_rag.settings import Settings, get_settings
from tgpp_rag.verification import entailment, judge, mechanical
from tgpp_rag.verification.claims import split_into_claims, strip_markers
from tgpp_rag.verification.entailment import SupportsEntailment

logger = get_logger(__name__)


def abstain(reason: str, retrieved: list[RetrievedChunk]) -> Answer:
    """Public so `qa.py` can short-circuit straight to an abstention when
    retrieval itself was insufficient, without fabricating a `DraftAnswer`
    just to hand it to `verify_and_finalize` for the same outcome."""
    return Answer(
        status=AnswerStatus.ABSTAINED,
        text="I don't have enough grounded information in the indexed 3GPP specs to answer this.",
        citations=[],
        claims=[],
        confidence=0.0,
        retrieved=retrieved,
        abstain_reason=reason,
    )


def _build_citations(
    claims: list[Claim], citation_map: dict[str, RetrievedChunk]
) -> list[Citation]:
    used_markers = {m for c in claims for m in c.citation_markers}
    citations = []
    for marker in sorted(used_markers, key=lambda m: int(m[1:])):
        rc = citation_map.get(marker)
        if rc is None:
            continue
        excerpt = rc.chunk.text[:220] + ("..." if len(rc.chunk.text) > 220 else "")
        citations.append(
            Citation(
                marker=f"[{marker}]",
                chunk_id=rc.chunk.chunk_id,
                label=rc.citation_label,
                quoted_span=excerpt,
            )
        )
    return citations


def verify_and_finalize(
    draft: DraftAnswer,
    retrieval: RetrievalResult,
    *,
    judge_provider: LLMProvider | None = None,
    settings: Settings | None = None,
    entailment_scorer: SupportsEntailment | None = None,
) -> Answer:
    """`entailment_scorer` defaults to the shared `EntailmentScorer`
    singleton (which loads a real NLI checkpoint); tests inject a fake here
    so the gate's aggregation logic can be exercised without downloading a
    model."""
    settings = settings or get_settings()

    if draft.llm_result.refused:
        return abstain(
            f"generation was declined by the model's safety classifiers "
            f"(category={draft.llm_result.refusal_category})",
            retrieval.chunks,
        )
    if draft.self_reported_abstain or not draft.text.strip():
        return abstain(
            "the model reported the retrieved evidence does not answer the question",
            retrieval.chunks,
        )

    claims = split_into_claims(draft.text)
    if not claims:
        return abstain(
            "no checkable claims could be extracted from the generated answer", retrieval.chunks
        )

    mechanical.check_all(claims, draft.citation_map)
    entailment.check_all(claims, draft.citation_map, entailment_scorer or get_entailment_scorer())

    if judge_provider is not None:
        judge.judge_borderline_claims(
            claims,
            draft.citation_map,
            judge_provider,
            band_low=settings.verify.judge_band_low,
            band_high=settings.verify.judge_band_high,
        )

    supported = [c for c in claims if c.final_verdict == ClaimVerdict.SUPPORTED]
    dropped = [c for c in claims if c.final_verdict != ClaimVerdict.SUPPORTED]

    if dropped:
        logger.info(
            "verification stripped %d/%d claim(s): %s",
            len(dropped),
            len(claims),
            [c.text[:80] for c in dropped],
        )

    if not supported:
        return abstain(
            "every claim in the generated answer failed citation or entailment verification",
            retrieval.chunks,
        )

    final_text = " ".join(
        strip_markers(c.text) + " " + c.citation_display for c in supported
    ).strip()
    status = AnswerStatus.GROUNDED if not dropped else AnswerStatus.PARTIAL
    confidence = len(supported) / len(claims)

    return Answer(
        status=status,
        text=final_text,
        citations=_build_citations(supported, draft.citation_map),
        claims=claims,
        confidence=round(confidence, 3),
        retrieved=retrieval.chunks,
    )
