from tgpp_rag.verification.claims import split_into_claims, strip_markers


def test_splits_on_sentence_boundaries_not_spec_numbers():
    text = "Per TS 23.501 the AMF selects an SMF. [S1] The SMF then manages the PDU session. [S2]"
    claims = split_into_claims(text)
    assert len(claims) == 2
    assert claims[0].citation_markers == ["S1"]
    assert claims[1].citation_markers == ["S2"]


def test_claim_with_multiple_citations():
    claims = split_into_claims("The AMF forwards the message to the SMF. [S1][S3]")
    assert claims[0].citation_markers == ["S1", "S3"]


def test_uncited_sentence_has_no_markers():
    claims = split_into_claims("This is a general statement with no citation.")
    assert claims[0].citation_markers == []


def test_empty_text_yields_no_claims():
    assert split_into_claims("") == []
    assert split_into_claims("   ") == []


def test_strip_markers_removes_brackets_only():
    assert strip_markers("The AMF does X. [S1][S2]") == "The AMF does X."
