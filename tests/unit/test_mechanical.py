from tests.conftest import make_retrieved
from tgpp_rag.domain.models import Claim
from tgpp_rag.verification.mechanical import check_all, check_claim_mechanically


def _citation_map():
    return {"S1": make_retrieved(), "S2": make_retrieved(chunk_id="other:1:0:0")}


def test_valid_citation_passes():
    claim = Claim(text="x", citation_markers=["S1"])
    assert check_claim_mechanically(claim, _citation_map()) is True


def test_fabricated_citation_fails():
    claim = Claim(text="x", citation_markers=["S9"])
    assert check_claim_mechanically(claim, _citation_map()) is False


def test_uncited_claim_fails():
    claim = Claim(text="x", citation_markers=[])
    assert check_claim_mechanically(claim, _citation_map()) is False


def test_one_bad_marker_among_several_fails_the_whole_claim():
    claim = Claim(text="x", citation_markers=["S1", "S9"])
    assert check_claim_mechanically(claim, _citation_map()) is False


def test_check_all_mutates_in_place():
    claims = [Claim(text="a", citation_markers=["S1"]), Claim(text="b", citation_markers=["S9"])]
    check_all(claims, _citation_map())
    assert claims[0].mechanical_ok is True
    assert claims[1].mechanical_ok is False
