from tgpp_rag.domain.models import ClausePath, SourceDocument, SpecRelease
from tgpp_rag.ingest.chunker import chunk_document
from tgpp_rag.ingest.parser_docx import HeadingNode, TableNode, TextNode


def _doc() -> SourceDocument:
    return SourceDocument(
        spec_id="23.501",
        series="23",
        title="System architecture for the 5G System",
        release=SpecRelease.REL17,
        version="17.9.0",
        source_url="https://example.invalid",
        local_path="/tmp/23501.docx",
    )


def test_one_chunk_per_leaf_clause():
    nodes = [
        HeadingNode(clause_path=ClausePath(numbers=(5,), title="Overview"), level=1),
        TextNode(text="This clause gives an overview."),
        HeadingNode(clause_path=ClausePath(numbers=(5, 1), title="AMF"), level=2),
        TextNode(text="The AMF terminates NAS signalling."),
        HeadingNode(clause_path=ClausePath(numbers=(5, 2), title="SMF"), level=2),
        TextNode(text="The SMF manages PDU sessions."),
    ]
    chunks = chunk_document(nodes, _doc())
    dotted = sorted({c.clause_path.dotted for c in chunks})
    assert dotted == ["5", "5.1", "5.2"]


def test_table_gets_its_own_tagged_chunk():
    nodes = [
        HeadingNode(clause_path=ClausePath(numbers=(6,), title="Identifiers"), level=1),
        TextNode(text="The following identifiers are defined."),
        TableNode(rows=[["Name", "Description"], ["SUPI", "Subscription Permanent Identifier"]]),
    ]
    chunks = chunk_document(nodes, _doc())
    tables = [c for c in chunks if c.is_table]
    assert len(tables) == 1
    assert "SUPI" in tables[0].text
    assert tables[0].clause_path.dotted == "6"


def test_boilerplate_clauses_are_skipped():
    nodes = [
        HeadingNode(clause_path=ClausePath(numbers=(1,), title="Scope"), level=1),
        TextNode(text="This document specifies procedures for the 5G System."),
        HeadingNode(clause_path=ClausePath(numbers=(2,), title="References"), level=1),
        TextNode(text="[1] TS 23.502."),
    ]
    chunks = chunk_document(nodes, _doc())
    assert chunks == []


def test_long_clause_is_split_with_overlap_and_shared_clause_path():
    long_text = " ".join(f"word{i}" for i in range(400))
    nodes = [
        HeadingNode(clause_path=ClausePath(numbers=(5, 4), title="Long clause"), level=2),
        TextNode(text=long_text),
    ]
    chunks = chunk_document(nodes, _doc())
    assert len(chunks) > 1
    assert all(c.clause_path.dotted == "5.4" for c in chunks)
    # Consecutive windows share exactly the configured overlap width (40
    # words) -- comparing a narrower slice than that isn't guaranteed to
    # intersect, since a 10-word slice off each end can land on disjoint
    # portions of a wider shared region.
    first_tail = chunks[0].text.split()[-40:]
    second_head = chunks[1].text.split()[:40]
    assert set(first_tail) & set(second_head)


def test_chunk_id_is_unique_across_all_chunks():
    nodes = [
        HeadingNode(clause_path=ClausePath(numbers=(5, i), title=f"Clause {i}"), level=2)
        for i in range(1, 6)
    ]
    interleaved = []
    for n in nodes:
        interleaved.append(n)
        interleaved.append(TextNode(text=f"Body text for {n.clause_path.title}."))
    chunks = chunk_document(interleaved, _doc())
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
