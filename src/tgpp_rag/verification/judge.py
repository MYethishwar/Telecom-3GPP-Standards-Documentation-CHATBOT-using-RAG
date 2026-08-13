"""Layer 3: LLM-judge escalation for claims the local NLI model is unsure about.

Cross-encoder NLI is fast and free but was trained on short, general-domain
sentence pairs -- it's confidently right at the extremes (obviously
entailed, obviously unrelated) and least reliable in the middle, exactly
where 3GPP's compound, conditionally-worded procedural sentences tend to
land ("if X and the UE supports Y, the AMF shall Z unless W"). Rather than
trust a mediocre mid-band score either way, claims whose entailment score
falls inside `judge_band_low..judge_band_high` are escalated to an LLM
judge with a narrow, single-purpose prompt: given exactly this premise and
this claim, is it supported, contradicted, or unsupported? No broader
context, no "does this sound plausible" -- just the entailment question a
human fact-checker would ask.

This layer is opt-in (`TGPP_VERIFY__JUDGE_ENABLED`) because it's the one
part of verification that costs API tokens; the mechanical and entailment
layers alone already catch fabricated citations and clear
premise/hypothesis mismatches for free.
"""

from __future__ import annotations

import json

from tgpp_rag.domain.models import Claim, ClaimVerdict, RetrievedChunk
from tgpp_rag.generation.providers.base import LLMProvider
from tgpp_rag.logging import get_logger
from tgpp_rag.verification.claims import strip_markers

logger = get_logger(__name__)

_JUDGE_SYSTEM = """\
You are a strict fact-checker. You will be given one PREMISE (a verbatim \
excerpt from a technical standard) and one CLAIM (a sentence asserted to \
be supported by that premise). Decide whether the premise supports the \
claim.

Respond with exactly one JSON object, no other text:
{"verdict": "supported" | "contradicted" | "unsupported", "rationale": "<one sentence>"}

- "supported": the premise directly states or clearly implies the claim.
- "contradicted": the premise states something that conflicts with the claim.
- "unsupported": the premise is silent on the claim, or only loosely related.
When genuinely unsure between "supported" and "unsupported", choose \
"unsupported" -- the cost of a false negative here is a stripped sentence, \
the cost of a false positive is a hallucination reaching the user.
"""


def _parse_verdict(raw_text: str) -> tuple[ClaimVerdict, str]:
    try:
        # The model may wrap the JSON in prose despite instructions; take
        # the first well-formed object rather than failing the whole claim
        # over a formatting slip.
        start, end = raw_text.index("{"), raw_text.rindex("}") + 1
        payload = json.loads(raw_text[start:end])
        return ClaimVerdict(payload["verdict"]), payload.get("rationale", "")
    except (ValueError, KeyError):
        logger.warning("judge response not parseable, treating as unsupported: %r", raw_text[:200])
        return ClaimVerdict.UNSUPPORTED, "judge response was not parseable"


def judge_claim(
    claim: Claim, citation_map: dict[str, RetrievedChunk], provider: LLMProvider
) -> Claim:
    premises = "\n\n".join(
        f"[{m}] {citation_map[m].chunk.text}" for m in claim.citation_markers if m in citation_map
    )
    hypothesis = strip_markers(claim.text)
    user_message = f"PREMISE:\n{premises}\n\nCLAIM:\n{hypothesis}"

    result = provider.complete(system=_JUDGE_SYSTEM, user=user_message, max_tokens=200)
    if result.refused or not result.text:
        claim.judge_verdict = ClaimVerdict.UNSUPPORTED
        claim.judge_rationale = "judge call refused or returned no output"
        return claim

    verdict, rationale = _parse_verdict(result.text)
    claim.judge_verdict = verdict
    claim.judge_rationale = rationale
    return claim


def judge_borderline_claims(
    claims: list[Claim],
    citation_map: dict[str, RetrievedChunk],
    provider: LLMProvider,
    *,
    band_low: float,
    band_high: float,
) -> None:
    for claim in claims:
        if claim.mechanical_ok is False or claim.entailment_score is None:
            continue
        if band_low <= claim.entailment_score <= band_high:
            judge_claim(claim, citation_map, provider)
