"""Exposes the curated spec catalog so the UI can render a spec filter
without hard-coding the list client-side."""

from __future__ import annotations

from fastapi import APIRouter

from tgpp_rag.ingest.catalog import CURATED_5G_CORE
from tgpp_rag.service.schemas import SpecOut

router = APIRouter(tags=["specs"])


@router.get("/specs", response_model=list[SpecOut])
def list_specs() -> list[SpecOut]:
    return [
        SpecOut(spec_id=s.spec_id, series=s.series, short_title=s.short_title)
        for s in CURATED_5G_CORE
    ]
