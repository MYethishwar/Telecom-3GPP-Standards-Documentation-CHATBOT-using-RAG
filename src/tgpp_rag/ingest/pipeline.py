"""Orchestrates fetch -> parse -> chunk -> embed -> index for the whole catalog.

This is the only module that touches the filesystem *and* the network *and*
the vector store -- every stage it calls is independently testable, but
someone reading `pipeline.py` top to bottom should see the entire ingestion
process in one place rather than having to trace imports across six modules.

Ingestion runs in two passes rather than one spec-at-a-time streaming pass,
because BM25 (`index/sparse.py`) needs corpus-wide document-frequency
statistics *before* it can encode a single chunk consistently. Pass one
fetches, parses, and chunks every spec, building the full chunk list in
memory (a few thousand short text chunks -- comfortably small). Pass two
fits BM25 on all of it, then embeds and upserts everything in one shot.
"""

from __future__ import annotations

import re
from pathlib import Path

from tgpp_rag.domain.models import Chunk, SourceDocument, SpecRelease
from tgpp_rag.index.embeddings import get_dense_embedder
from tgpp_rag.index.sparse import BM25Encoder
from tgpp_rag.index.store import ClauseStore
from tgpp_rag.ingest.catalog import CURATED_5G_CORE, SpecRef
from tgpp_rag.ingest.chunker import chunk_document
from tgpp_rag.ingest.fetcher import FetchedSpec, fetch_all
from tgpp_rag.ingest.parser_docx import parse_docx
from tgpp_rag.logging import get_logger

logger = get_logger(__name__)

DEFAULT_BM25_PATH = Path("data/index/bm25.json")

# "23501-h90.zip" -> version "17.9.0". 3GPP's letter-major-version scheme
# increments one letter per release; f-i (Rel-15..18) was confirmed from
# the original design notes, j/k (Rel-19/20) from a live fetch against the
# real archive while building this (the curated catalog's current specs
# resolved to "j70"/"j30" and "k20"/"k00"/"k30" tags). Anything past 'k' is
# still reported as the raw opaque tag instead of extrapolated further, so
# a citation never claims a release this mapping hasn't actually observed.
_LETTER_TO_RELEASE_MAJOR = {"f": 15, "g": 16, "h": 17, "i": 18, "j": 19, "k": 20}


def _release_from_version_tag(tag: str) -> tuple[SpecRelease, str]:
    match = re.match(r"^([a-z])(\d)(\d)$", tag.lower())
    if not match:
        return SpecRelease.UNKNOWN, tag
    letter, minor, patch = match.groups()
    major = _LETTER_TO_RELEASE_MAJOR.get(letter)
    if major is None:
        return SpecRelease.UNKNOWN, tag
    version_str = f"{major}.{int(minor)}.{int(patch)}"
    try:
        release = SpecRelease(f"Rel-{major}")
    except ValueError:
        release = SpecRelease.UNKNOWN
    return release, version_str


def parse_and_chunk(fetched: FetchedSpec) -> list[Chunk]:
    release, version = _release_from_version_tag(fetched.version)
    doc = SourceDocument(
        spec_id=fetched.spec.spec_id,
        series=fetched.spec.series,
        title=fetched.spec.short_title,
        release=release,
        version=version,
        source_url=fetched.spec.archive_dir_url,
        local_path=str(fetched.docx_path),
    )
    nodes = parse_docx(fetched.docx_path)
    chunks = chunk_document(nodes, doc)
    if not chunks:
        logger.warning(
            "no chunks extracted from %s -- parser may not match this doc's layout", doc.spec_id
        )
    return chunks


def index_chunks(
    chunks: list[Chunk],
    store: ClauseStore,
    *,
    bm25_path: Path = DEFAULT_BM25_PATH,
    batch_size: int = 256,
) -> BM25Encoder:
    """Fit BM25 over the whole corpus, then embed and upsert in batches so
    memory stays bounded even if the curated catalog grows well past its
    current dozen specs."""
    embedder = get_dense_embedder()
    bm25 = BM25Encoder()
    bm25.fit([c.text for c in chunks])
    bm25.save(bm25_path)
    logger.info("fit BM25 on %d chunks, vocab size %d", len(chunks), len(bm25.vocab))

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        dense_vectors = embedder.embed_passages([c.text for c in batch])
        sparse_vectors = [bm25.encode_document(c.text) for c in batch]
        store.upsert_chunks(batch, dense_vectors, sparse_vectors)
        logger.info("indexed batch %d-%d / %d", start, start + len(batch), len(chunks))

    return bm25


def run_ingestion(
    specs: list[SpecRef] | None = None,
    *,
    raw_dir: Path = Path("data/raw"),
    bm25_path: Path = DEFAULT_BM25_PATH,
    store: ClauseStore | None = None,
) -> dict[str, int]:
    """End-to-end: fetch every curated spec, parse, chunk, fit BM25, embed,
    and upsert into Qdrant. Returns a per-spec chunk count so the CLI can
    print a summary and CI can assert the run actually produced something.
    """
    specs = specs or CURATED_5G_CORE
    store = store or ClauseStore()
    store.ensure_collection()

    fetched = fetch_all(specs, raw_dir)
    if len(fetched) < len(specs):
        missing = {s.spec_id for s in specs} - {f.spec.spec_id for f in fetched}
        logger.warning("failed to fetch %d/%d specs: %s", len(missing), len(specs), sorted(missing))

    all_chunks: list[Chunk] = []
    counts: dict[str, int] = {}
    for f in fetched:
        chunks = parse_and_chunk(f)
        counts[f.spec.spec_id] = len(chunks)
        all_chunks.extend(chunks)

    if not all_chunks:
        logger.error("no chunks produced across %d fetched specs -- nothing to index", len(fetched))
        return counts

    index_chunks(all_chunks, store, bm25_path=bm25_path)
    return counts
