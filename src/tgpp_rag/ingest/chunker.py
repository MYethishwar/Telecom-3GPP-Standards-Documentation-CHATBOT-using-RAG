"""Turns a parsed node stream into retrieval chunks aligned to clause boundaries.

The chunking rule is deliberately simple and stated up front, because it is
the single decision that most determines whether citations are trustworthy:

    One chunk never spans two leaf clauses. A long leaf clause is split into
    several chunks that all keep the same `clause_path`, so every citation
    still resolves to one section number a reader can look up -- it just
    might not be the *whole* section.

This is the opposite default from generic RAG chunkers (fixed token windows
with overlap, blind to document structure), and it's the reason 3GPP is a
good fit for a from-scratch chunker rather than an off-the-shelf splitter:
the clause hierarchy already *is* the right chunk boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

from tgpp_rag.domain.models import Chunk, ClausePath, SourceDocument
from tgpp_rag.ingest.normalize import clean_whitespace
from tgpp_rag.ingest.parser_docx import HeadingNode, Node, TableNode, TextNode, should_skip_clause

# Sized for the embedding model's effective context and for keeping a chunk
# small enough that a cross-encoder rerank score reflects one coherent idea
# rather than an average over several. ~120 words of overlap carries the
# preceding sentence's antecedent into the next chunk, which matters for
# clauses full of "it shall then..." procedural prose.
_MAX_CHUNK_WORDS = 220
_OVERLAP_WORDS = 40


def _estimate_tokens(text: str) -> int:
    # A word-count proxy, not a real tokenizer -- this only drives chunk
    # sizing decisions, never anything billed, so exactness isn't the point.
    return int(len(text.split()) * 1.3)


@dataclass
class _OpenClause:
    path: ClausePath
    parent_dotted: str | None
    parts: list[str]


def _split_long_text(words: list[str]) -> list[list[str]]:
    if len(words) <= _MAX_CHUNK_WORDS:
        return [words]
    windows: list[list[str]] = []
    start = 0
    step = _MAX_CHUNK_WORDS - _OVERLAP_WORDS
    while start < len(words):
        windows.append(words[start : start + _MAX_CHUNK_WORDS])
        if start + _MAX_CHUNK_WORDS >= len(words):
            break
        start += step
    return windows


def _flush_clause(clause: _OpenClause, doc: SourceDocument, seq: int) -> list[Chunk]:
    text = clean_whitespace("\n\n".join(p for p in clause.parts if p.strip()))
    if not text:
        return []
    words = text.split()
    windows = _split_long_text(words)
    chunks: list[Chunk] = []
    for i, window in enumerate(windows):
        window_text = " ".join(window)
        suffix = f"#{i}" if len(windows) > 1 else ""
        chunk_id = f"{doc.spec_id}:{clause.path.dotted}{suffix}:{seq}:{i}"
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                spec_id=doc.spec_id,
                series=doc.series,
                release=doc.release,
                version=doc.version,
                clause_path=clause.path,
                parent_clause_dotted=clause.parent_dotted,
                text=f"{clause.path} — {window_text}" if i == 0 else window_text,
                is_table=False,
                token_count=_estimate_tokens(window_text),
            )
        )
    return chunks


def chunk_document(nodes: list[Node], doc: SourceDocument) -> list[Chunk]:
    """Group parsed nodes by leaf clause and emit one or more `Chunk`s per
    clause. Tables get their own chunk (tagged `is_table=True`) rather than
    being flattened into surrounding prose, since a table row retrieved on
    its own is only useful if the reader can tell it's tabular data.
    """
    chunks: list[Chunk] = []
    current: _OpenClause | None = None
    heading_stack: list[ClausePath] = []
    seq = 0

    def parent_of(path: ClausePath) -> str | None:
        # Nearest ancestor still on the stack, by depth -- not `path.parent()`,
        # because a heading can jump levels (e.g. straight from a "5" cover
        # heading to "5.1.1" with no "5.1" of its own).
        for ancestor in reversed(heading_stack):
            if ancestor.depth < path.depth:
                return ancestor.dotted
        return None

    for node in nodes:
        if isinstance(node, HeadingNode):
            if current is not None:
                chunks.extend(_flush_clause(current, doc, seq))
                seq += 1
            heading_stack = [h for h in heading_stack if h.depth < node.clause_path.depth]
            heading_stack.append(node.clause_path)
            if should_skip_clause(node.clause_path.title):
                current = None
                continue
            current = _OpenClause(
                path=node.clause_path,
                parent_dotted=parent_of(node.clause_path),
                parts=[],
            )
        elif isinstance(node, TextNode):
            if current is not None:
                current.parts.append(node.text)
        elif isinstance(node, TableNode):
            if current is None:
                continue
            table_text = clean_whitespace(node.as_text())
            if not table_text:
                continue
            chunk_id = f"{doc.spec_id}:{current.path.dotted}:table:{seq}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    spec_id=doc.spec_id,
                    series=doc.series,
                    release=doc.release,
                    version=doc.version,
                    clause_path=current.path,
                    parent_clause_dotted=current.parent_dotted,
                    text=f"{current.path} (table) — {table_text}",
                    is_table=True,
                    token_count=_estimate_tokens(table_text),
                )
            )
            seq += 1

    if current is not None:
        chunks.extend(_flush_clause(current, doc, seq))

    return chunks
