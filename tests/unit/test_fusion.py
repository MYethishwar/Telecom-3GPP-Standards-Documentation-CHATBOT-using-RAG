from tgpp_rag.retrieval.fusion import reciprocal_rank_fusion


def test_item_ranked_first_in_both_lists_wins():
    dense = ["a", "b", "c"]
    sparse = ["a", "c", "b"]
    scores = reciprocal_rank_fusion([dense, sparse])
    assert max(scores, key=scores.get) == "a"


def test_agreement_beats_a_single_strong_ranking():
    # "b" ranks #2 in both lists; "a" ranks #1 in dense but is absent from
    # sparse entirely. Two consistent medium ranks (two positive terms)
    # should outscore one strong rank with nothing to add from the other
    # arm (one positive term) -- note this specifically requires *absence*,
    # not just a worse rank: RRF's 1/(k+rank) terms are close enough at
    # nearby ranks that "worst rank in one list" alone doesn't reliably
    # beat "best rank in the other" the way outright absence does.
    dense = ["a", "b", "x1", "x2"]
    sparse = ["c", "b", "x3", "x4"]
    scores = reciprocal_rank_fusion([dense, sparse])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]
    assert "a" not in sparse and "c" not in dense  # sanity-check the premise itself


def test_item_absent_from_a_list_still_scores_from_the_other():
    dense = ["a", "b"]
    sparse = ["c"]
    scores = reciprocal_rank_fusion([dense, sparse])
    assert set(scores) == {"a", "b", "c"}
    assert scores["a"] > scores["b"]  # rank 0 beats rank 1 within the same list


def test_empty_rankings_produce_empty_scores():
    assert reciprocal_rank_fusion([[], []]) == {}


def test_k_dampens_rank_differences():
    ranking = ["a", "b"]
    tight = reciprocal_rank_fusion([ranking], k=1)
    loose = reciprocal_rank_fusion([ranking], k=1000)
    # A larger k compresses the gap between rank 1 and rank 2 towards equal.
    assert (tight["a"] - tight["b"]) > (loose["a"] - loose["b"])
