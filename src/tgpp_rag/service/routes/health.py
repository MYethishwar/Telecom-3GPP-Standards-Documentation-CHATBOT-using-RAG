"""Liveness/readiness. Split rather than merged into one endpoint because
they mean different things to an orchestrator: liveness answers "is the
process up", readiness answers "can it actually serve a question right
now" (Qdrant reachable, BM25 fitted) -- a load balancer should route
traffic based on the second, not the first.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter

from tgpp_rag.index.store import get_clause_store
from tgpp_rag.ingest.pipeline import DEFAULT_BM25_PATH
from tgpp_rag.service.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health")
def liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", response_model=HealthResponse)
def readiness() -> HealthResponse:
    store = get_clause_store()
    try:
        count = store.count()
        reachable = True
    except Exception:
        count = 0
        reachable = False

    bm25_fitted = Path(DEFAULT_BM25_PATH).exists()
    ready = reachable and bm25_fitted and count > 0
    return HealthResponse(
        status="ready" if ready else "not_ready",
        qdrant_reachable=reachable,
        indexed_chunks=count,
        bm25_fitted=bm25_fitted,
    )
