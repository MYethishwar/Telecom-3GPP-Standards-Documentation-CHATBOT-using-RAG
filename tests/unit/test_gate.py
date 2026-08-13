"""Exercises the verification gate's aggregation logic with fake models
standing in for the NLI scorer and the judge LLM -- what's under test here
is the *policy* (mechanical -> entailment -> judge -> strip/abstain), not
whether any particular model is good at entailment."""

from __future__ import annotations

from dataclasses import dataclass

from tests.conftest import make_retrieved
from tgpp_rag.domain.models import AnswerStatus
from tgpp_rag.generation.answerer import DraftAnswer
from tgpp_rag.generation.providers.base import LLMResult, LLMUsage
from tgpp_rag.retrieval.pipeline import RetrievalResult, RetrievalTrace
from tgpp_rag.retrieval.query_analysis import QueryAnalysis
from tgpp_rag.settings import get_settings
from tgpp_rag.verification.gate import verify_and_finalize


@dataclass
class FakeScorer:
    """Returns a fixed score per (premise, hypothesis) pair, falling back
    to a default for anything not explicitly stubbed."""

    scores: dict[tuple[str, str], float]
    default: float = 0.9

    def entailment_probability(self, premise: str, hypothesis: str) -> float:
        return self.scores.get((premise, hypothesis), self.default)


class FakeJudge:
    def __init__(self, verdict_json: str) -> None:
        self.verdict_json = verdict_json

    def complete(self, *, system: str, user: str, max_tokens: int) -> LLMResult:
        return LLMResult(
            text=self.verdict_json,
            model="fake-judge",
            stop_reason="end_turn",
            usage=LLMUsage(input_tokens=10, output_tokens=10),
        )


def _retrieval_result(chunks) -> RetrievalResult:
    trace = RetrievalTrace(
        query_analysis=QueryAnalysis(raw_query="q", expanded_query="q"),
        dense_candidates=len(chunks),
        sparse_candidates=len(chunks),
        fused_candidates=len(chunks),
        reranked=len(chunks),
        kept=len(chunks),
    )
    return RetrievalResult(chunks=chunks, sufficient=True, trace=trace)


def _draft(text: str, citation_map) -> DraftAnswer:
    result = LLMResult(
        text=text,
        model="fake",
        stop_reason="end_turn",
        usage=LLMUsage(input_tokens=1, output_tokens=1),
    )
    return DraftAnswer(
        text=text, citation_map=citation_map, llm_result=result, self_reported_abstain=False
    )


def test_fully_supported_answer_is_grounded():
    rc = make_retrieved()
    citation_map = {"S1": rc}
    draft = _draft("The AMF selects an SMF. [S1]", citation_map)
    settings = get_settings().model_copy(
        update={"verify": get_settings().verify.model_copy(update={"min_entailment": 0.5})}
    )

    answer = verify_and_finalize(
        draft,
        _retrieval_result([rc]),
        settings=settings,
        entailment_scorer=FakeScorer(scores={}, default=0.95),
    )

    assert answer.status == AnswerStatus.GROUNDED
    assert answer.confidence == 1.0
    assert "[S1]" in answer.text


def test_partially_supported_answer_strips_the_bad_claim():
    rc = make_retrieved()
    citation_map = {"S1": rc}
    draft = _draft(
        "The AMF selects an SMF. [S1] The AMF also brews coffee for the UE. [S1]", citation_map
    )
    scorer = FakeScorer(
        scores={
            (rc.chunk.text, "The AMF selects an SMF."): 0.95,
            (rc.chunk.text, "The AMF also brews coffee for the UE."): 0.02,
        }
    )

    answer = verify_and_finalize(draft, _retrieval_result([rc]), entailment_scorer=scorer)

    assert answer.status == AnswerStatus.PARTIAL
    assert "coffee" not in answer.text
    assert "selects an SMF" in answer.text
    assert answer.confidence == 0.5


def test_fabricated_citation_causes_full_abstain_when_it_is_the_only_claim():
    rc = make_retrieved()
    citation_map = {"S1": rc}
    draft = _draft("The AMF does something exotic. [S9]", citation_map)

    answer = verify_and_finalize(
        draft, _retrieval_result([rc]), entailment_scorer=FakeScorer(scores={}, default=0.99)
    )

    assert answer.status == AnswerStatus.ABSTAINED
    assert answer.citations == []


def test_self_reported_abstain_short_circuits_before_claim_splitting():
    rc = make_retrieved()
    draft = _draft("The provided material does not cover this topic.", {"S1": rc})
    draft.self_reported_abstain = True

    answer = verify_and_finalize(
        draft, _retrieval_result([rc]), entailment_scorer=FakeScorer(scores={})
    )

    assert answer.status == AnswerStatus.ABSTAINED
    assert answer.claims == []


def test_refused_generation_abstains_with_category_in_reason():
    rc = make_retrieved()
    result = LLMResult(
        text="",
        model="fake",
        stop_reason="refusal",
        usage=LLMUsage(input_tokens=1, output_tokens=0),
        refused=True,
        refusal_category="cyber",
    )
    draft = DraftAnswer(
        text="", citation_map={"S1": rc}, llm_result=result, self_reported_abstain=False
    )

    answer = verify_and_finalize(
        draft, _retrieval_result([rc]), entailment_scorer=FakeScorer(scores={})
    )

    assert answer.status == AnswerStatus.ABSTAINED
    assert "cyber" in answer.abstain_reason


def test_borderline_claim_is_escalated_to_the_judge_and_its_verdict_wins():
    rc = make_retrieved()
    citation_map = {"S1": rc}
    draft = _draft("The AMF does something borderline. [S1]", citation_map)
    # Land the entailment score inside the default judge band (0.35-0.75).
    scorer = FakeScorer(scores={(rc.chunk.text, "The AMF does something borderline."): 0.5})
    judge_provider = FakeJudge('{"verdict": "supported", "rationale": "close enough"}')

    answer = verify_and_finalize(
        draft, _retrieval_result([rc]), entailment_scorer=scorer, judge_provider=judge_provider
    )

    assert answer.status == AnswerStatus.GROUNDED
    assert answer.claims[0].judge_verdict.value == "supported"
