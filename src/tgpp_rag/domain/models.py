"""Shared types that flow between pipeline stages.

These are plain pydantic models rather than dataclasses because they cross
process boundaries (Qdrant payloads, the FastAPI response body, the eval
harness's JSONL) and benefit from validation + JSON (de)serialisation at
every one of those edges.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SpecRelease(StrEnum):
    """3GPP releases relevant to current 5G deployments. A clause is tagged
    with the release of the document it came from, which lets a query like
    "in Release 17" become a metadata filter instead of a hope."""

    REL15 = "Rel-15"
    REL16 = "Rel-16"
    REL17 = "Rel-17"
    REL18 = "Rel-18"
    REL19 = "Rel-19"
    REL20 = "Rel-20"
    UNKNOWN = "unknown"


class ClausePath(BaseModel):
    """A clause's position in a spec's numbering hierarchy, e.g. the
    "5.4.1.2" in "5.4.1.2 Registration procedure". Kept structured (not just
    a string) so retrieval can expand "give me 5.4.1" to all of 5.4.1.x, and
    so a hit can be widened to its parent clause for fuller context without
    re-parsing the document.
    """

    numbers: tuple[int, ...]
    title: str

    @property
    def dotted(self) -> str:
        return ".".join(str(n) for n in self.numbers)

    @property
    def depth(self) -> int:
        return len(self.numbers)

    def parent(self) -> ClausePath | None:
        if self.depth <= 1:
            return None
        return ClausePath(numbers=self.numbers[:-1], title="")

    def __str__(self) -> str:
        return f"{self.dotted} {self.title}".strip()


class SourceDocument(BaseModel):
    """One ingested spec document, e.g. TS 23.501 v17.9.0."""

    spec_id: str  # "23.501"
    series: str  # "23" -- the 3GPP series number, used for series-level filtering
    title: str
    release: SpecRelease
    version: str  # "17.9.0"
    source_url: str
    local_path: str


class Chunk(BaseModel):
    """The retrieval unit. Boundaries follow clause structure, not a fixed
    token window -- a chunk is either one short clause or a bounded slice of
    a long one, so a citation always points at something a reader can look
    up by section number."""

    chunk_id: str
    spec_id: str
    series: str
    release: SpecRelease
    version: str
    clause_path: ClausePath
    parent_clause_dotted: str | None
    text: str
    is_table: bool = False
    token_count: int


class RetrievedChunk(BaseModel):
    """A `Chunk` plus the numbers that got it here, kept through to the
    final answer so the UI's "retrieval trace" panel and the eval harness
    can both explain *why* a chunk was cited, not just *that* it was."""

    chunk: Chunk
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    @property
    def citation_label(self) -> str:
        return f"TS {self.chunk.spec_id} §{self.chunk.clause_path.dotted}"


class Citation(BaseModel):
    """A citation as it appears attached to one sentence of the generated
    answer -- the label shown in the UI, plus the exact chunk it resolves to
    so the mechanical verifier can check the quote against the source."""

    marker: str  # "[S1]"
    chunk_id: str
    label: str  # "TS 24.501 §5.5.1.2.5"
    quoted_span: str | None = None  # verbatim excerpt the claim leans on, if any


class ClaimVerdict(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"


class Claim(BaseModel):
    """One atomic, checkable statement extracted from a generated answer,
    together with the citation(s) it claims to be backed by and the verdict
    each verification layer reached about it. A sentence may cite more than
    one evidence block ("...[S1][S3]"); the claim is judged supported if
    the *strongest* of its citations supports it -- a sentence isn't wrong
    just because one of several citations was a weak one."""

    text: str
    citation_markers: list[str] = Field(default_factory=list)
    mechanical_ok: bool | None = None
    entailment_score: float | None = None
    judge_verdict: ClaimVerdict | None = None
    judge_rationale: str | None = None

    @property
    def citation_display(self) -> str:
        return "".join(f"[{m}]" for m in self.citation_markers)

    @property
    def final_verdict(self) -> ClaimVerdict:
        if self.mechanical_ok is False:
            return ClaimVerdict.UNSUPPORTED
        if self.judge_verdict is not None:
            return self.judge_verdict
        if self.entailment_score is not None:
            from tgpp_rag.settings import get_settings

            if self.entailment_score >= get_settings().verify.min_entailment:
                return ClaimVerdict.SUPPORTED
            return ClaimVerdict.UNSUPPORTED
        return ClaimVerdict.UNSUPPORTED


class AnswerStatus(StrEnum):
    GROUNDED = "grounded"  # every claim verified against cited evidence
    PARTIAL = "partial"  # some claims stripped for lacking support
    ABSTAINED = "abstained"  # insufficient evidence or all claims failed verification


class Answer(BaseModel):
    """The final response returned to a caller: text, citations, the
    verification status that produced it, and enough of the pipeline's
    internals to make "why did it say this" answerable without re-running
    anything."""

    status: AnswerStatus
    text: str
    citations: list[Citation]
    claims: list[Claim]
    confidence: float  # fraction of claims that ended SUPPORTED
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    abstain_reason: str | None = None
