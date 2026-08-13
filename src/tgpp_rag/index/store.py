"""Qdrant-backed clause store: one collection, two named vectors.

Dense and sparse vectors live on the *same* point rather than in two
separate collections. That's what makes this "one hybrid store" instead of
"two retrieval systems glued together in application code" -- a single
upsert writes both representations, a single point carries both scores, and
there is no risk of the two indexes drifting out of sync with each other.

Point IDs are UUID5-derived from the chunk ID rather than the chunk ID
itself, because Qdrant point IDs must be an unsigned int or a UUID. The
human-readable chunk ID still round-trips through the payload, so nothing
about citations or debugging depends on the point ID's shape.
"""

from __future__ import annotations

import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    SparseVectorParams,
    VectorParams,
)
from qdrant_client.models import (
    SparseVector as QdrantSparseVector,
)

from tgpp_rag.domain.models import Chunk, ClausePath, RetrievedChunk, SpecRelease
from tgpp_rag.index.sparse import SparseVector
from tgpp_rag.logging import get_logger
from tgpp_rag.settings import Settings, get_settings

logger = get_logger(__name__)

_NAMESPACE = uuid.UUID("6f6d6567-3467-5070-8000-000000000000")  # arbitrary, fixed, project-scoped


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def _payload_from_chunk(chunk: Chunk) -> dict:
    return {
        "chunk_id": chunk.chunk_id,
        "spec_id": chunk.spec_id,
        "series": chunk.series,
        "release": chunk.release.value,
        "version": chunk.version,
        "clause_numbers": list(chunk.clause_path.numbers),
        "clause_dotted": chunk.clause_path.dotted,
        "clause_title": chunk.clause_path.title,
        "parent_clause_dotted": chunk.parent_clause_dotted,
        "text": chunk.text,
        "is_table": chunk.is_table,
        "token_count": chunk.token_count,
    }


def _require_payload(payload: dict | None) -> dict:
    """`with_payload=True` guarantees Qdrant actually returns a payload for
    every point at runtime; the client's stubs still type it as optional
    because the *parameter* can be turned off. Fail loudly here rather than
    silently substituting `{}` and letting `_chunk_from_payload` raise a
    confusing `KeyError` deeper in -- a point with no payload at all means
    something upstream corrupted the index, and that's worth its own error.
    """
    if payload is None:
        raise RuntimeError("Qdrant point returned no payload despite with_payload=True")
    return payload


def _chunk_from_payload(payload: dict) -> Chunk:
    return Chunk(
        chunk_id=payload["chunk_id"],
        spec_id=payload["spec_id"],
        series=payload["series"],
        release=SpecRelease(payload["release"]),
        version=payload["version"],
        clause_path=ClausePath(
            numbers=tuple(payload["clause_numbers"]), title=payload["clause_title"]
        ),
        parent_clause_dotted=payload.get("parent_clause_dotted"),
        text=payload["text"],
        is_table=payload.get("is_table", False),
        token_count=payload.get("token_count", 0),
    )


class RetrievalFilter:
    """A typed builder for the metadata filters retrieval can apply --
    kept separate from raw Qdrant `Filter` construction so query analysis
    (`retrieval/query_analysis.py`) never has to know Qdrant's filter DSL."""

    def __init__(
        self,
        spec_ids: list[str] | None = None,
        series: list[str] | None = None,
        releases: list[SpecRelease] | None = None,
    ) -> None:
        self.spec_ids = spec_ids
        self.series = series
        self.releases = releases

    def to_qdrant(self) -> Filter | None:
        conditions: list[FieldCondition] = []
        if self.spec_ids:
            conditions.append(FieldCondition(key="spec_id", match=MatchAny(any=self.spec_ids)))
        if self.series:
            conditions.append(FieldCondition(key="series", match=MatchAny(any=self.series)))
        if self.releases:
            conditions.append(
                FieldCondition(key="release", match=MatchAny(any=[r.value for r in self.releases]))
            )
        if not conditions:
            return None
        # `Filter.must` accepts `list[<big union of condition types>]`.
        # `list` is invariant in mypy, so a `list[FieldCondition]` -- every
        # condition built above genuinely is one -- doesn't satisfy that
        # broader list type structurally, even though passing it is safe.
        return Filter(must=conditions)  # type: ignore[arg-type]


class ClauseStore:
    def __init__(
        self, settings: Settings | None = None, client: QdrantClient | None = None
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or QdrantClient(
            url=self.settings.qdrant.url, api_key=self.settings.qdrant.api_key
        )
        self.collection = self.settings.qdrant.collection

    def ensure_collection(self) -> None:
        try:
            self.client.get_collection(self.collection)
            return
        except (UnexpectedResponse, ValueError):
            pass
        logger.info("creating Qdrant collection %s", self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                "dense": VectorParams(
                    size=self.settings.models.embedding_dim, distance=Distance.COSINE
                )
            },
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )
        # Payload indexes make metadata-filtered search (e.g. "only Rel-17")
        # fast instead of a full collection scan-and-filter.
        for field in ("spec_id", "series", "release"):
            self.client.create_payload_index(
                self.collection, field_name=field, field_schema=PayloadSchemaType.KEYWORD
            )

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector],
    ) -> None:
        points = [
            PointStruct(
                id=_point_id(chunk.chunk_id),
                vector={
                    "dense": dense,
                    "sparse": QdrantSparseVector(indices=sparse.indices, values=sparse.values),
                },
                payload=_payload_from_chunk(chunk),
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search_dense(
        self, query_vector: list[float], limit: int, filt: RetrievalFilter | None = None
    ) -> list[RetrievedChunk]:
        hits = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            using="dense",
            limit=limit,
            query_filter=filt.to_qdrant() if filt else None,
            with_payload=True,
        ).points
        return [
            RetrievedChunk(
                chunk=_chunk_from_payload(_require_payload(h.payload)), dense_score=h.score
            )
            for h in hits
        ]

    def search_sparse(
        self, query_vector: SparseVector, limit: int, filt: RetrievalFilter | None = None
    ) -> list[RetrievedChunk]:
        if not query_vector.indices:
            return []
        hits = self.client.query_points(
            collection_name=self.collection,
            query=QdrantSparseVector(indices=query_vector.indices, values=query_vector.values),
            using="sparse",
            limit=limit,
            query_filter=filt.to_qdrant() if filt else None,
            with_payload=True,
        ).points
        return [
            RetrievedChunk(
                chunk=_chunk_from_payload(_require_payload(h.payload)), sparse_score=h.score
            )
            for h in hits
        ]

    def get_clause_chunks(self, spec_id: str, clause_dotted: str) -> list[Chunk]:
        """All chunks belonging to one clause (its own leaf plus any table
        chunks), used for parent-clause expansion so a narrowly-retrieved
        sub-chunk can be widened to its full surrounding section."""
        hits, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="spec_id", match=MatchValue(value=spec_id)),
                    FieldCondition(key="clause_dotted", match=MatchValue(value=clause_dotted)),
                ]
            ),
            limit=50,
            with_payload=True,
        )
        return [_chunk_from_payload(_require_payload(h.payload)) for h in hits]

    def count(self) -> int:
        return self.client.count(self.collection).count


@lru_cache
def get_clause_store() -> ClauseStore:
    return ClauseStore()
