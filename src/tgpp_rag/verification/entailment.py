"""Layer 2: local NLI entailment. Free, offline, always on for mechanically-valid claims.

Layer 1 (mechanical.py) checks that a citation exists; this layer checks
that the citation actually says what the claim says it says. It treats the
generated sentence as an NLI *hypothesis* and the cited chunk's text as the
*premise*, and asks a dedicated entailment model -- not the generator
itself -- whether the premise entails the hypothesis.

Using a separate model for this (rather than asking the generator "are you
sure?") matters: a model that hallucinated a claim will confidently
re-affirm it if asked to grade its own work, because the hallucination and
the self-check share the same failure mode. An independent cross-encoder
trained specifically for entailment has no such incentive to agree with
itself.
"""

from __future__ import annotations

from typing import Protocol

from tgpp_rag.domain.models import Claim, RetrievedChunk
from tgpp_rag.verification.claims import strip_markers


class SupportsEntailment(Protocol):
    """The one method this layer actually needs from `EntailmentScorer`.
    Typing against this instead of the concrete class means a test can
    inject a fake scorer (see `tests/unit/test_gate.py`) without pulling in
    a real NLI checkpoint -- structural typing, not a mock framework."""

    def entailment_probability(self, premise: str, hypothesis: str) -> float: ...


def score_claim(
    claim: Claim, citation_map: dict[str, RetrievedChunk], scorer: SupportsEntailment
) -> float:
    """Score against every cited chunk and keep the strongest -- a claim
    correctly backed by its best citation isn't penalised for also citing a
    second, weaker one."""
    hypothesis = strip_markers(claim.text)
    premises = [citation_map[m].chunk.text for m in claim.citation_markers if m in citation_map]
    if not premises:
        return 0.0
    return max(scorer.entailment_probability(premise, hypothesis) for premise in premises)


def check_all(
    claims: list[Claim], citation_map: dict[str, RetrievedChunk], scorer: SupportsEntailment
) -> None:
    for claim in claims:
        if claim.mechanical_ok is False:
            # Already dead on arrival -- no citation to check entailment
            # against, and running the model would just measure noise.
            claim.entailment_score = 0.0
            continue
        claim.entailment_score = score_claim(claim, citation_map, scorer)
