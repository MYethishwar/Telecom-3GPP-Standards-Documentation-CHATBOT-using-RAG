"""Pulls structured intent out of a free-text question before it's embedded.

Telecom questions are unusually explicit about what they want: "per TS
24.501" names a document, "in Release 17" names a release, "AMF" is an
acronym with a canonical expansion. None of that should be left for the
embedding model to infer statistically when it can be extracted with a
regex and turned into an exact metadata filter -- filters don't have
recall problems the way similarity search does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from tgpp_rag.domain.models import SpecRelease
from tgpp_rag.index.store import RetrievalFilter
from tgpp_rag.ingest.normalize import expand_acronyms

# "TS 24.501", "TS24.501", "3GPP TS 23.501", or a bare "24.501" -- 3GPP spec
# numbers are always <series>.<number> with the series being 1-2 digits.
_SPEC_ID_RE = re.compile(r"\b(?:3GPP\s+)?(?:TS\s*)?(\d{2}\.\d{3})\b", re.IGNORECASE)
_RELEASE_RE = re.compile(r"\b(?:release|rel)[\s-]*(\d{1,2})\b", re.IGNORECASE)
_CLAUSE_RE = re.compile(r"(?:§|clause|section)\s*(\d+(?:\.\d+)*)", re.IGNORECASE)


@dataclass
class QueryAnalysis:
    raw_query: str
    expanded_query: str
    spec_ids: list[str] = field(default_factory=list)
    releases: list[SpecRelease] = field(default_factory=list)
    clause_hint: str | None = None

    def to_filter(self) -> RetrievalFilter | None:
        if not self.spec_ids and not self.releases:
            return None
        return RetrievalFilter(
            spec_ids=self.spec_ids or None,
            releases=self.releases or None,
        )


def analyze_query(query: str) -> QueryAnalysis:
    spec_ids = sorted(set(_SPEC_ID_RE.findall(query)))

    releases: list[SpecRelease] = []
    for match in _RELEASE_RE.finditer(query):
        try:
            releases.append(SpecRelease(f"Rel-{match.group(1)}"))
        except ValueError:
            continue

    clause_match = _CLAUSE_RE.search(query)
    clause_hint = clause_match.group(1) if clause_match else None

    return QueryAnalysis(
        raw_query=query,
        expanded_query=expand_acronyms(query),
        spec_ids=spec_ids,
        releases=releases,
        clause_hint=clause_hint,
    )
