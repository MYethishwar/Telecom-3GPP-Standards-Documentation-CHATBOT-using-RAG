"""End-to-end retrieval: query -> filtered, fused, reranked, sufficiency-checked evidence.

The sufficiency gate at the end of this module is the retrieval half of the
project's anti-hallucination story: generation is never even attempted on
weak evidence. A model asked to answer from three barely-relevant chunks
will confidently synthesize something plausible-sounding regardless -- the
only reliable fix is to not ask it to, which means the decision has to be
made here, before a single generation token is spent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tgpp_rag.domain.models import RetrievedChunk
from tgpp_rag.index.embeddings import get_dense_embedder, get_reranker
from tgpp_rag.index.sparse import BM25Encoder
from tgpp_rag.index.store import ClauseStore, get_clause_store
from tgpp_rag.ingest.pipeline import DEFAULT_BM25_PATH
from tgpp_rag.logging import get_logger
from tgpp_rag.retrieval.fusion import reciprocal_rank_fusion
from tgpp_rag.retrieval.query_analysis import QueryAnalysis, analyze_query
from tgpp_rag.settings import Settings, get_settings

logger = get_logger(__name__)


@dataclass
class RetrievalTrace:
    """Per-stage candidate counts and the query analysis that produced
    them -- surfaced to the API response so the UI's debug panel and the
    eval harness can both show *why* a set of chunks was chosen, not just
    which chunks won."""

    query_analysis: QueryAnalysis
    dense_candidates: int
    sparse_candidates: int
    fused_candidates: int
    reranked: int
    kept: int


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    sufficient: bool
    trace: RetrievalTrace
    insufficiency_reason: str | None = None


class BM25NotFittedError(RuntimeError):
    """Raised when retrieval is attempted before `make ingest` has run.
    Distinct from a generic file-not-found so the API layer can turn it into
    a clear 503 instead of a stack trace."""


_bm25_cache: dict[Path, BM25Encoder] = {}


def _load_bm25(path: Path = DEFAULT_BM25_PATH) -> BM25Encoder:
    if path not in _bm25_cache:
        if not path.exists():
            raise BM25NotFittedError(
                f"no BM25 vocabulary at {path} -- run `tgpp ingest` before serving queries"
            )
        _bm25_cache[path] = BM25Encoder.load(path)
    return _bm25_cache[path]


# Found by running this against the real, fully-indexed corpus: a single
# very long clause (e.g. TS 24.501 6.1.4.2) can split into a dozen-plus
# overlapping sub-chunks (see `ingest/chunker.py`). Expanding one reranked
# hit to *all* of its siblings let one such clause balloon the evidence
# block to a dozen-plus entries -- each silently inheriting the seed's
# rerank score rather than being scored on its own -- crowding out other
# genuinely-reranked clauses and inflating the generation prompt for no
# proportional benefit. Capping per-seed keeps the "recover surrounding
# context" intent without letting one clause's chunk count dominate.
_MAX_SIBLINGS_PER_SEED = 3


def _expand_to_parent_clauses(
    chunks: list[RetrievedChunk], store: ClauseStore
) -> list[RetrievedChunk]:
    """Widen each hit's own clause to include sibling sub-chunks of the same
    clause (see `ingest/chunker.py` -- a long clause is split into several
    chunks sharing one `clause_path`). This recovers context a naive
    sub-chunk hit would miss, without ever pulling in a *different* clause
    the reranker didn't actually endorse -- and without letting one
    unusually long clause crowd out everything else (see
    `_MAX_SIBLINGS_PER_SEED` above).
    """
    seen_chunk_ids = {rc.chunk.chunk_id for rc in chunks}
    expanded = list(chunks)
    for rc in chunks:
        siblings = store.get_clause_chunks(rc.chunk.spec_id, rc.chunk.clause_path.dotted)
        added = 0
        for sibling in siblings:
            if added >= _MAX_SIBLINGS_PER_SEED:
                break
            if sibling.chunk_id not in seen_chunk_ids and not sibling.is_table:
                seen_chunk_ids.add(sibling.chunk_id)
                expanded.append(RetrievedChunk(chunk=sibling, rerank_score=rc.rerank_score))
                added += 1
    return expanded


def retrieve(
    query: str,
    *,
    settings: Settings | None = None,
    store: ClauseStore | None = None,
    bm25_path: Path = DEFAULT_BM25_PATH,
    spec_id_override: list[str] | None = None,
) -> RetrievalResult:
    settings = settings or get_settings()
    store = store or get_clause_store()
    cfg = settings.retrieval

    analysis = analyze_query(query)
    if spec_id_override:
        # An explicit UI/API filter takes precedence over spec IDs the
        # query-analysis regex happened to spot in the question text.
        analysis.spec_ids = spec_id_override
    filt = analysis.to_filter()

    embedder = get_dense_embedder()
    bm25 = _load_bm25(bm25_path)

    dense_hits = store.search_dense(
        embedder.embed_query(analysis.expanded_query), cfg.candidates_per_arm, filt
    )
    sparse_hits = store.search_sparse(
        bm25.encode_query(analysis.expanded_query), cfg.candidates_per_arm, filt
    )

    by_id = {rc.chunk.chunk_id: rc for rc in dense_hits}
    for rc in sparse_hits:
        if rc.chunk.chunk_id in by_id:
            by_id[rc.chunk.chunk_id].sparse_score = rc.sparse_score
        else:
            by_id[rc.chunk.chunk_id] = rc

    fused_scores = reciprocal_rank_fusion(
        [
            [rc.chunk.chunk_id for rc in dense_hits],
            [rc.chunk.chunk_id for rc in sparse_hits],
        ],
        k=cfg.rrf_k,
    )
    for chunk_id, score in fused_scores.items():
        by_id[chunk_id].rrf_score = score

    fused_ranked = sorted(by_id.values(), key=lambda rc: rc.rrf_score or 0.0, reverse=True)

    reranker = get_reranker()
    rerank_pool = fused_ranked[: cfg.candidates_per_arm]
    rerank_scores = reranker.score(analysis.raw_query, [rc.chunk.text for rc in rerank_pool])
    for rc, score in zip(rerank_pool, rerank_scores, strict=True):
        rc.rerank_score = score

    reranked = sorted(rerank_pool, key=lambda rc: rc.rerank_score or 0.0, reverse=True)
    kept = [
        rc
        for rc in reranked[: cfg.rerank_top_k]
        if (rc.rerank_score or 0.0) >= cfg.min_rerank_score
    ]

    if cfg.expand_to_parent_clause and kept:
        kept = _expand_to_parent_clauses(kept, store)

    trace = RetrievalTrace(
        query_analysis=analysis,
        dense_candidates=len(dense_hits),
        sparse_candidates=len(sparse_hits),
        fused_candidates=len(fused_ranked),
        reranked=len(reranked),
        kept=len(kept),
    )

    strong_evidence = [
        rc for rc in kept if rc.rerank_score is None or rc.rerank_score >= cfg.min_rerank_score
    ]
    if len(strong_evidence) < cfg.min_evidence_chunks:
        reason = (
            f"only {len(strong_evidence)} chunk(s) scored above the relevance floor "
            f"({cfg.min_rerank_score}); need at least {cfg.min_evidence_chunks}"
        )
        logger.info("insufficient evidence for query: %s", reason)
        return RetrievalResult(
            chunks=kept, sufficient=False, trace=trace, insufficiency_reason=reason
        )

    return RetrievalResult(chunks=kept, sufficient=True, trace=trace)
