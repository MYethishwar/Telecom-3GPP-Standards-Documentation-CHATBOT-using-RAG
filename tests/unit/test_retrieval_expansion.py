"""Regression test for a real bug found by running retrieval against the
live, fully-indexed corpus: a single unusually long clause (TS 24.501
6.1.4.2, which split into a dozen-plus overlapping sub-chunks) expanded
into that many near-duplicate evidence entries, each silently inheriting
its seed's rerank score. See `retrieval/pipeline.py::_MAX_SIBLINGS_PER_SEED`.
"""

from __future__ import annotations

from dataclasses import dataclass

from tests.conftest import make_chunk, make_retrieved
from tgpp_rag.retrieval.pipeline import _expand_to_parent_clauses


@dataclass
class FakeStore:
    """Stands in for `ClauseStore.get_clause_chunks` -- returns a fixed
    list of sibling chunks regardless of which clause is asked for, which
    is all `_expand_to_parent_clauses` needs to exercise its capping logic."""

    siblings: list

    def get_clause_chunks(self, spec_id: str, clause_dotted: str):
        return self.siblings


def _long_clause_siblings(n: int):
    return [
        make_chunk(
            chunk_id=f"24.501:6.1.4.2#{i}:0:{i}", clause_dotted="6.1.4.2", text=f"window {i}"
        )
        for i in range(n)
    ]


def test_expansion_caps_siblings_pulled_in_per_seed():
    seed = make_retrieved(clause_dotted="6.1.4.2", rerank_score=0.543)
    # 12 siblings available (mirrors the real TS 24.501 clause that
    # triggered this fix), none of which are the seed's own chunk_id.
    store = FakeStore(siblings=_long_clause_siblings(12))

    expanded = _expand_to_parent_clauses([seed], store)

    # 1 seed + at most _MAX_SIBLINGS_PER_SEED added, not all 12.
    assert len(expanded) <= 1 + 3
    assert len(expanded) > 1  # the cap doesn't mean "add nothing"


def test_expansion_does_not_duplicate_chunks_already_present():
    seed = make_retrieved(chunk_id="24.501:6.1.4.2#0:0:0", clause_dotted="6.1.4.2")
    # The store "helpfully" returns the seed's own chunk among the siblings.
    store = FakeStore(siblings=[seed.chunk, *_long_clause_siblings(2)])

    expanded = _expand_to_parent_clauses([seed], store)

    ids = [rc.chunk.chunk_id for rc in expanded]
    assert len(ids) == len(set(ids))


def test_expanded_siblings_inherit_the_seeds_rerank_score():
    seed = make_retrieved(clause_dotted="6.1.4.2", rerank_score=0.42)
    store = FakeStore(siblings=_long_clause_siblings(2))

    expanded = _expand_to_parent_clauses([seed], store)

    assert all(rc.rerank_score == 0.42 for rc in expanded)


def test_multiple_seeds_each_get_their_own_cap():
    seed_a = make_retrieved(chunk_id="a", clause_dotted="6.1.4.2", rerank_score=0.5)
    seed_b = make_retrieved(chunk_id="b", clause_dotted="7.2.1", rerank_score=0.6)

    class PerClauseStore:
        def get_clause_chunks(self, spec_id: str, clause_dotted: str):
            return _long_clause_siblings(10)

    expanded = _expand_to_parent_clauses([seed_a, seed_b], PerClauseStore())

    # 2 seeds + up to 3 siblings each = at most 8, not 2 + 20.
    assert len(expanded) <= 2 + 3 + 3
