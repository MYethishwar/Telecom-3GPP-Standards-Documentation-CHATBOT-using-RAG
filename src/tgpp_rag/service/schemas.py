"""HTTP request/response contracts.

Kept separate from `domain/models.py` on purpose: the domain models are the
pipeline's internal vocabulary and can change shape as the pipeline evolves
(e.g. adding a new verification field), while these are the wire contract
the frontend depends on. `AnswerResponse.from_domain` is the one place that
translation happens, so a domain-model change can't silently break the API
without a compile error here.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from tgpp_rag.domain.models import Answer, AnswerStatus, RetrievedChunk


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    spec_ids: list[str] | None = Field(
        default=None, description="Restrict retrieval to these spec numbers, e.g. ['23.501']"
    )


class CitationOut(BaseModel):
    marker: str
    chunk_id: str
    label: str
    quoted_span: str | None


class ClaimOut(BaseModel):
    text: str
    citations: str
    verdict: str
    entailment_score: float | None
    judge_rationale: str | None


class RetrievedChunkOut(BaseModel):
    label: str
    clause_title: str
    dense_score: float | None
    sparse_score: float | None
    rerank_score: float | None
    text_preview: str

    @classmethod
    def from_domain(cls, rc: RetrievedChunk) -> RetrievedChunkOut:
        return cls(
            label=rc.citation_label,
            clause_title=rc.chunk.clause_path.title,
            dense_score=rc.dense_score,
            sparse_score=rc.sparse_score,
            rerank_score=rc.rerank_score,
            text_preview=rc.chunk.text[:300],
        )


class RetrievalTraceOut(BaseModel):
    expanded_query: str
    spec_filter: list[str]
    release_filter: list[str]
    dense_candidates: int
    sparse_candidates: int
    fused_candidates: int
    reranked: int
    kept: int
    chunks: list[RetrievedChunkOut]


class AnswerResponse(BaseModel):
    status: AnswerStatus
    text: str
    confidence: float
    citations: list[CitationOut]
    claims: list[ClaimOut]
    abstain_reason: str | None
    retrieval_trace: RetrievalTraceOut | None = None

    @classmethod
    def from_domain(cls, answer: Answer, trace: RetrievalTraceOut | None = None) -> AnswerResponse:
        return cls(
            status=answer.status,
            text=answer.text,
            confidence=answer.confidence,
            citations=[
                CitationOut(
                    marker=c.marker, chunk_id=c.chunk_id, label=c.label, quoted_span=c.quoted_span
                )
                for c in answer.citations
            ],
            claims=[
                ClaimOut(
                    text=c.text,
                    citations=c.citation_display,
                    verdict=c.final_verdict.value,
                    entailment_score=c.entailment_score,
                    judge_rationale=c.judge_rationale,
                )
                for c in answer.claims
            ],
            abstain_reason=answer.abstain_reason,
            retrieval_trace=trace,
        )


class HealthResponse(BaseModel):
    status: str
    qdrant_reachable: bool
    indexed_chunks: int
    bm25_fitted: bool


class SpecOut(BaseModel):
    spec_id: str
    series: str
    short_title: str
