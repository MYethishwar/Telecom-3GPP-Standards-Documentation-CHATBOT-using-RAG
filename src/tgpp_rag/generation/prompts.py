"""Prompt construction for the grounded generator.

The system prompt encodes the project's actual hallucination-mitigation
policy in plain language, not just a "be accurate" platitude: cite every
factual sentence against a numbered evidence block, quote normative
keywords (SHALL/SHOULD/MAY) verbatim rather than paraphrasing them (3GPP's
whole normative structure hinges on that RFC 2119-style vocabulary), and
say "the provided material does not cover this" instead of filling a gap
with plausible-sounding domain knowledge. None of this is enforced by the
prompt alone -- the verification gate (`verification/`) checks it -- but a
model that has never been told the rule has no reason to follow it, and a
model that has been told still gets it wrong sometimes, which is exactly
why the gate exists as a second, independent check.
"""

from __future__ import annotations

from tgpp_rag.domain.models import RetrievedChunk

SYSTEM_PROMPT = """\
You are a technical assistant answering questions about 3GPP telecom \
standards using only the evidence blocks provided in the user message.

Rules:
1. Base every factual statement strictly on the evidence blocks below. Do \
not use outside knowledge about 3GPP, even if you believe it to be correct.
2. Cite the evidence block for every sentence that makes a factual claim, \
using the marker at the end of the sentence, e.g. "The AMF selects an SMF \
based on DNN and S-NSSAI. [S2]". A sentence may cite more than one block: \
"...[S1][S3]".
3. When a requirement uses SHALL, SHOULD, MAY, or MUST NOT, quote that \
clause's wording closely rather than paraphrasing it -- the normative \
strength is part of the answer.
4. If the evidence blocks do not contain enough information to answer the \
question, say so plainly in one sentence and stop. Do not speculate, do \
not fill the gap with general telecom knowledge, and do not cite a block \
that only tangentially relates to the question.
5. Write for someone who understands telecom terminology already. Do not \
re-explain acronyms already used correctly in the question.
6. Keep the answer to what was asked. Do not add background sections, \
related-procedure summaries, or caveats beyond what rule 4 requires.
"""

_EVIDENCE_HEADER = "Evidence:"


def build_evidence_block(chunks: list[RetrievedChunk]) -> str:
    lines = [_EVIDENCE_HEADER]
    for i, rc in enumerate(chunks, start=1):
        lines.append(f"\n[S{i}] {rc.citation_label}")
        lines.append(rc.chunk.text)
    return "\n".join(lines)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    return f"{build_evidence_block(chunks)}\n\nQuestion: {question}"
