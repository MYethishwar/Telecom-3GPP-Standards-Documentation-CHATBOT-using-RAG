from tests.conftest import make_retrieved
from tgpp_rag.domain.models import Answer, AnswerStatus, Citation
from tgpp_rag.eval.metrics import (
    citation_spec_precision,
    clause_hit_rank,
    is_answered,
    is_correctly_abstained,
    keyword_coverage,
    reciprocal_rank,
)


def test_clause_hit_rank_matches_spec_and_prefix():
    chunks = [
        make_retrieved(spec_id="24.501", clause_dotted="1.1"),
        make_retrieved(spec_id="23.501", clause_dotted="5.4.1.2"),
    ]
    assert clause_hit_rank(chunks, "23.501", "5.4") == 2


def test_clause_hit_rank_none_when_absent():
    chunks = [make_retrieved(spec_id="24.501", clause_dotted="1.1")]
    assert clause_hit_rank(chunks, "33.501", None) is None


def test_reciprocal_rank():
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0


def test_keyword_coverage_partial_match():
    assert keyword_coverage("The AMF selects an SMF.", ["AMF", "UPF"]) == 0.5


def test_keyword_coverage_no_expected_keywords_is_full_score():
    assert keyword_coverage("anything at all", []) == 1.0


def test_citation_spec_precision():
    answer = Answer(
        status=AnswerStatus.GROUNDED,
        text="x",
        citations=[
            Citation(marker="[S1]", chunk_id="a", label="TS 23.501 §5.4"),
            Citation(marker="[S2]", chunk_id="b", label="TS 24.501 §5.5"),
        ],
        claims=[],
        confidence=1.0,
    )
    assert citation_spec_precision(answer, "23.501") == 0.5


def test_is_answered_and_is_correctly_abstained():
    grounded = Answer(
        status=AnswerStatus.GROUNDED, text="x", citations=[], claims=[], confidence=1.0
    )
    abstained = Answer(
        status=AnswerStatus.ABSTAINED, text="x", citations=[], claims=[], confidence=0.0
    )
    assert is_answered(grounded) is True
    assert is_answered(abstained) is False
    assert is_correctly_abstained(abstained) is True
    assert is_correctly_abstained(grounded) is False
