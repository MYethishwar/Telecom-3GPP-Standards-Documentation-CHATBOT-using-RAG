"""Reciprocal Rank Fusion: combines the dense and sparse rankings into one.

RRF is used instead of a weighted blend of raw scores because cosine
similarity and BM25 scores live on different, incomparable scales -- there
is no principled weight that converts one into units of the other. RRF
sidesteps the problem entirely by discarding scores and fusing on *rank*:
a chunk's fused score is the sum of `1 / (k + rank)` across every ranked
list it appears in. It needs no tuning, has no scale-mismatch failure mode,
and is the standard baseline fusion method in the IR literature (Cormack
et al., 2009) for exactly this reason.
"""

from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """`rankings` is one ordered list of chunk IDs per retrieval arm (dense,
    sparse, ...), best match first. Returns every chunk ID that appeared in
    at least one list, mapped to its fused score, highest first when sorted.

    `k` is RRF's damping constant -- 60 is the value from the original TREC
    experiments and is not sensitive to small changes; it exists to prevent
    a rank-1 item in one list from completely dominating a rank-1 item in
    another when list lengths differ.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return scores
