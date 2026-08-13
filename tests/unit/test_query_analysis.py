from tgpp_rag.domain.models import SpecRelease
from tgpp_rag.retrieval.query_analysis import analyze_query


def test_extracts_bare_spec_id():
    analysis = analyze_query("What does 24.501 say about registration?")
    assert analysis.spec_ids == ["24.501"]


def test_extracts_ts_prefixed_spec_id():
    analysis = analyze_query("Per TS 33.501, how is SUCI computed?")
    assert analysis.spec_ids == ["33.501"]


def test_extracts_release_mention():
    analysis = analyze_query("What changed for network slicing in Release 17?")
    assert SpecRelease.REL17 in analysis.releases


def test_extracts_clause_hint():
    analysis = analyze_query("Explain clause 5.4.1.2 of the registration procedure")
    assert analysis.clause_hint == "5.4.1.2"


def test_no_spec_mentioned_yields_no_filter():
    analysis = analyze_query("What is network slicing?")
    assert analysis.spec_ids == []
    assert analysis.to_filter() is None


def test_expanded_query_appends_acronym_glossary():
    analysis = analyze_query("What does the AMF do?")
    assert "Access and Mobility Management Function" in analysis.expanded_query
