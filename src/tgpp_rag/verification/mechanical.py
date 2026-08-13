"""Layer 1: mechanical citation validation. Free, deterministic, always on.

This layer never looks at meaning -- it only checks facts about the
citation itself, the way a compiler checks that a variable exists before
worrying about what it's used for:

  - Does the cited marker correspond to a chunk that was actually retrieved
    and shown to the model? (Catches fabricated citations -- a model
    inventing "[S7]" when only five blocks were provided.)
  - Does every sentence carry at least one citation? (Catches uncited
    assertions slipping past the system prompt's instruction.)

A claim that fails here is unsupported by definition, regardless of what
Layer 2 (entailment) or Layer 3 (judge) would have said -- there's no
scenario where a citation to a nonexistent source is fine because the
sentence happens to be true.
"""

from __future__ import annotations

from tgpp_rag.domain.models import Claim, RetrievedChunk


def check_claim_mechanically(claim: Claim, citation_map: dict[str, RetrievedChunk]) -> bool:
    if not claim.citation_markers:
        return False
    return all(marker in citation_map for marker in claim.citation_markers)


def check_all(claims: list[Claim], citation_map: dict[str, RetrievedChunk]) -> None:
    """Mutates each claim's `mechanical_ok` in place -- this layer is cheap
    enough that there's no reason to make it return a new list instead of
    annotating the ones the caller already has."""
    for claim in claims:
        claim.mechanical_ok = check_claim_mechanically(claim, citation_map)
