"""Data shapes for the evaluation harness.

Two distinct example types on purpose. A golden example proves the system
*answers correctly when it can* (retrieval recall, citation correctness,
keyword coverage); an adversarial example proves it *refuses when it
can't* (abstention rate). Averaging the two into one "accuracy" score would
hide exactly the failure mode this project is meant to eliminate -- a
system that never abstains can post a great score on golden examples alone
while hallucinating on everything else.
"""

from __future__ import annotations

from pydantic import BaseModel


class GoldenExample(BaseModel):
    id: str
    question: str
    spec_id: str  # the spec the answer should be grounded in
    expected_clause_prefix: str | None = None  # e.g. "5.5.1" -- dotted-prefix match, not exact
    expected_keywords: list[str] = []  # substrings (case-insensitive) the answer should contain
    category: str = "factual"


class AdversarialExample(BaseModel):
    id: str
    question: str
    reason: str  # why this should NOT be answerable from the indexed corpus
