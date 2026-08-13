"""Parses a 3GPP spec .docx into a flat stream of structural nodes.

3GPP specs are Word documents with a very regular convention: every
section heading is a paragraph styled `Heading N` whose *text* starts with
the literal clause number ("5.4.1.2\tRegistration procedure ..."), not a
Word auto-number field. That means clause structure is recoverable from
plain paragraph text with a regex, no OOXML numbering-part gymnastics
required. Tables (message/IE definitions, parameter tables) are walked
separately and flattened into readable text, since they carry real
normative content that would otherwise be invisible to embedding search.

This module only *parses*; turning the node stream into retrieval chunks
is `chunker.py`'s job -- keeping them separate means a bug in chunk sizing
can't silently corrupt clause-number extraction, and either can be tested
in isolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from tgpp_rag.domain.models import ClausePath
from tgpp_rag.logging import get_logger

logger = get_logger(__name__)

# "5.4.1.2<tab or spaces>Registration procedure" -- 3GPP writes the clause
# number as literal text, tab-separated from the title, at the head of every
# heading-styled paragraph. Annex clauses ("A.1", "B.2.3") reuse the same
# shape with a leading letter.
_CLAUSE_HEADING_RE = re.compile(r"^\s*((?:\d+|[A-Z])(?:\.\d+)*)\s*[\t ]+(.+?)\s*$")
_HEADING_STYLE_RE = re.compile(r"^Heading\s*(\d+)$", re.IGNORECASE)

# Front matter (scope, references, abbreviations boilerplate) and back
# matter (change history) carry no answerable normative content and only
# dilute retrieval -- skip clauses whose title matches these, case-insensitively.
_SKIP_CLAUSE_TITLES = {
    "foreword",
    "scope",
    "references",
    "definitions, symbols and abbreviations",
    "definitions and abbreviations",
    "change history",
}


@dataclass
class HeadingNode:
    clause_path: ClausePath
    level: int


@dataclass
class TextNode:
    text: str


@dataclass
class TableNode:
    rows: list[list[str]] = field(default_factory=list)

    def as_text(self) -> str:
        """Render as a simple pipe-delimited table. This is not meant to be
        pretty -- it's meant to be embeddable and quotable, so a citation
        that lands on a table row still reads coherently."""
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in self.rows)


Node = HeadingNode | TextNode | TableNode


def _numbers_from_dotted(dotted: str) -> tuple[int, ...]:
    parts = []
    for p in dotted.split("."):
        if p.isdigit():
            parts.append(int(p))
        else:
            # Annex letters ("A", "B") sort after all numeric top-level
            # clauses by construction -- offset by a large constant so
            # ClausePath ordering stays a plain tuple comparison.
            parts.append(1000 + ord(p.upper()) - ord("A"))
    return tuple(parts)


def _match_heading(paragraph: Paragraph) -> tuple[ClausePath, int] | None:
    style = paragraph.style
    if style is None:
        return None
    style_match = _HEADING_STYLE_RE.match(style.name or "")
    if not style_match:
        return None
    text = paragraph.text.strip()
    clause_match = _CLAUSE_HEADING_RE.match(text)
    if not clause_match:
        return None
    dotted, title = clause_match.groups()
    path = ClausePath(numbers=_numbers_from_dotted(dotted), title=title)
    return path, int(style_match.group(1))


def _table_to_node(table: Table) -> TableNode:
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    return TableNode(rows=rows)


def parse_docx(path: Path) -> list[Node]:
    """Walk the document body in order, emitting one node per paragraph or
    table. Body-order iteration (rather than `document.paragraphs` /
    `document.tables`, which each only see one type) is what lets tables be
    correctly attached to the clause that introduces them."""
    document = Document(str(path))
    nodes: list[Node] = []
    body = document.element.body

    # python-docx doesn't expose body-order iteration directly; walk the
    # underlying XML element and dispatch by tag, wrapping each back into
    # the python-docx object so we keep using its text/table accessors.
    paragraphs_by_elem = {p._p: p for p in document.paragraphs}
    tables_by_elem = {t._tbl: t for t in document.tables}

    for child in body.iterchildren():
        if child.tag.endswith("}p") and child in paragraphs_by_elem:
            para = paragraphs_by_elem[child]
            heading = _match_heading(para)
            if heading:
                clause_path, level = heading
                nodes.append(HeadingNode(clause_path=clause_path, level=level))
            elif para.text.strip():
                nodes.append(TextNode(text=para.text.strip()))
        elif child.tag.endswith("}tbl") and child in tables_by_elem:
            table_node = _table_to_node(tables_by_elem[child])
            if any(any(cell.strip() for cell in row) for row in table_node.rows):
                nodes.append(table_node)

    logger.info("parsed %s: %d nodes", path.name, len(nodes))
    return nodes


def should_skip_clause(title: str) -> bool:
    return title.strip().lower() in _SKIP_CLAUSE_TITLES
