"""Splits a generated answer into atomic, independently-verifiable claims.

The verification gate can only check what it can isolate. A paragraph is
too coarse a unit -- one unsupported clause buried in an otherwise-grounded
paragraph would pass or fail as a whole, either hiding the problem or
discarding good content along with it. Sentences are the practical atomic
unit: 3GPP-answer sentences are short and single-claim by construction
(the system prompt asks for exactly this), and each one already carries
its own citation marker(s) for the mechanical and entailment checks to
key off.
"""

from __future__ import annotations

import re

from tgpp_rag.domain.models import Claim

# A sentence boundary is: sentence-ending punctuation, optionally followed
# by the citation marker(s) that trail it ("...an SMF. [S1]" -- the system
# prompt always places markers *after* the sentence they support, with a
# space before them), then whitespace, then the next sentence's capital
# letter. The two groups are *matched*, not just looked behind/ahead at --
# Python's `re` has no variable-length lookbehind, and `\[S\d+\]` is
# variable-length once you allow more than nine sources -- so they're
# captured and re-attached to the preceding sentence in `split_into_claims`
# instead of being discarded as part of the separator.
#
# Deliberately does *not* split on the periods inside spec numbers
# ("23.501") or clause paths ("5.4.1.2"): those are never followed by
# whitespace, so the mandatory `\s+` before the next sentence never matches
# there.
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?])\s*((?:\[S\d+\])*)\s+(?=[A-Z])")
_MARKER_RE = re.compile(r"\[S(\d+)\]")


def _sentences(text: str) -> list[str]:
    # `re.split` with a 2-group pattern returns, per match:
    # [..., <punctuation>, <markers>, <text up to the next match or the end>, ...]
    # -- three items per match, not two -- so the walk below advances by 3,
    # not by the number of groups. Getting this stride wrong reattaches the
    # wrong text segment to the wrong sentence, which is exactly what an
    # `IndexError` (or, worse, a silently-wrong split with no error at all)
    # would look like here.
    parts = _SENTENCE_BOUNDARY_RE.split(text)
    sentences: list[str] = []
    buf = parts[0]
    i = 1
    while i < len(parts) - 1:
        buf += parts[i] + parts[i + 1]  # the punctuation and any trailing markers
        sentences.append(buf)
        buf = parts[i + 2]  # text before the next match (or the final tail)
        i += 3
    if buf.strip():
        sentences.append(buf)
    return sentences


def split_into_claims(answer_text: str) -> list[Claim]:
    text = answer_text.strip()
    if not text:
        return []

    claims: list[Claim] = []
    for sentence in _sentences(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        markers = [f"S{m}" for m in _MARKER_RE.findall(sentence)]
        claims.append(Claim(text=sentence, citation_markers=markers))
    return claims


def strip_markers(text: str) -> str:
    """Removes citation markers for display contexts that show their own
    citation UI (e.g. hover cards) instead of the bracketed inline form."""
    return _MARKER_RE.sub("", text).strip()
