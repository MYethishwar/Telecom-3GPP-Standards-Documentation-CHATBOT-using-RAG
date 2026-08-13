"""Shared fixtures. Kept deliberately free of anything that touches the
network, Qdrant, or a real model checkpoint -- those live behind the
`integration` marker so `pytest -m "not integration"` (the default in CI)
runs in seconds on a laptop with nothing else installed.
"""

from __future__ import annotations

import pytest

from tgpp_rag.domain.models import Chunk, ClausePath, RetrievedChunk, SpecRelease


def make_chunk(
    chunk_id: str = "23.501:5.4.1.2:0:0",
    spec_id: str = "23.501",
    clause_dotted: str = "5.4.1.2",
    title: str = "Registration procedure",
    text: str | None = None,
    is_table: bool = False,
) -> Chunk:
    numbers = tuple(int(p) for p in clause_dotted.split("."))
    body = text or f"{clause_dotted} {title} — the AMF shall perform the described steps."
    return Chunk(
        chunk_id=chunk_id,
        spec_id=spec_id,
        series=spec_id.split(".")[0],
        release=SpecRelease.REL17,
        version="17.9.0",
        clause_path=ClausePath(numbers=numbers, title=title),
        parent_clause_dotted=".".join(clause_dotted.split(".")[:-1]) or None,
        text=body,
        is_table=is_table,
        token_count=len(body.split()),
    )


def make_retrieved(**kwargs) -> RetrievedChunk:
    chunk_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k in {"chunk_id", "spec_id", "clause_dotted", "title", "text", "is_table"}
    }
    score_kwargs = {k: v for k, v in kwargs.items() if k not in chunk_kwargs}
    return RetrievedChunk(chunk=make_chunk(**chunk_kwargs), **score_kwargs)


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        make_chunk(
            chunk_id="23.501:5.4.1.2:0:0",
            clause_dotted="5.4.1.2",
            title="AMF selection",
            text="5.4.1.2 AMF selection — the RAN selects an AMF based on the requested NSSAI and the UE's temporary identity.",
        ),
        make_chunk(
            chunk_id="24.501:5.5.1.2:0:0",
            spec_id="24.501",
            clause_dotted="5.5.1.2",
            title="Registration procedure for initial registration",
            text="5.5.1.2 Registration procedure for initial registration — the UE shall send a REGISTRATION REQUEST message to the AMF.",
        ),
        make_chunk(
            chunk_id="33.501:6.1.3:0:0",
            spec_id="33.501",
            clause_dotted="6.1.3",
            title="5G AKA",
            text="6.1.3 5G AKA — the AUSF shall verify the authentication response received from the UE.",
        ),
    ]
