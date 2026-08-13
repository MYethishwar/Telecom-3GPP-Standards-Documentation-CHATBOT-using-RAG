"""Pure metric functions over one QA run's output.

Kept as standalone functions taking plain values (not `QAResult` objects)
so each one is trivially unit-testable without standing up retrieval or an
LLM -- see `tests/unit/test_eval_metrics.py`.
"""

from __future__ import annotations

from tgpp_rag.domain.models import Answer, AnswerStatus, RetrievedChunk


def clause_hit_rank(
    chunks: list[RetrievedChunk], spec_id: str, clause_prefix: str | None
) -> int | None:
    """1-indexed rank of the first chunk matching the expected spec (and,
    if given, clause prefix), or None if no such chunk was retrieved.
    Prefix match rather than exact match: the ground truth was set from
    public knowledge of clause numbering, which can drift by a sub-level
    across releases -- "5.5.1" should still count as a hit against a chunk
    filed under "5.5.1.2"."""
    for rank, rc in enumerate(chunks, start=1):
        if rc.chunk.spec_id != spec_id:
            continue
        if clause_prefix is None:
            return rank
        if rc.chunk.clause_path.dotted.startswith(clause_prefix):
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def keyword_coverage(answer_text: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0  # nothing to check -- don't penalise examples with no keyword ground truth
    text_lower = answer_text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in text_lower)
    return hits / len(expected_keywords)


def citation_spec_precision(answer: Answer, expected_spec_id: str) -> float:
    """Of the citations actually used in the final answer, what fraction
    point to the spec the question was about? A low score here means the
    system is citing something real but off-topic rather than fabricating
    -- a different failure mode than a bare hallucination, and one this
    metric is specifically designed to catch."""
    if not answer.citations:
        return 0.0
    on_spec = sum(1 for c in answer.citations if c.label.split()[1] == expected_spec_id)
    return on_spec / len(answer.citations)


def is_correctly_abstained(answer: Answer) -> bool:
    return answer.status == AnswerStatus.ABSTAINED


def is_answered(answer: Answer) -> bool:
    return answer.status in (AnswerStatus.GROUNDED, AnswerStatus.PARTIAL)
