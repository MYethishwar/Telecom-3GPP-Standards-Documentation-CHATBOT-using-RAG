"""3GPP acronym glossary and query-side text normalisation.

3GPP prose is acronym-dense to the point that a naive embedding model sees
"AMF" and "Access and Mobility Management Function" as nearly unrelated
strings. We do not rewrite the corpus (that would put paraphrased text in
front of a reader expecting the standard's exact wording) -- instead,
`expand_acronyms` is applied query-side in retrieval, appending expansions
so the embedder gets both forms to match against.
"""

from __future__ import annotations

import re

# Not exhaustive -- covers the acronyms that actually appear across the
# curated spec set (see ingest/catalog.py). Extend as new specs are added.
GLOSSARY: dict[str, str] = {
    "AMF": "Access and Mobility Management Function",
    "SMF": "Session Management Function",
    "UPF": "User Plane Function",
    "UE": "User Equipment",
    "gNB": "next generation Node B",
    "NG-RAN": "Next Generation Radio Access Network",
    "NAS": "Non-Access-Stratum",
    "RRC": "Radio Resource Control",
    "PDU": "Protocol Data Unit",
    "QoS": "Quality of Service",
    "SBA": "Service Based Architecture",
    "SBI": "Service Based Interface",
    "NRF": "Network Repository Function",
    "PCF": "Policy Control Function",
    "UDM": "Unified Data Management",
    "UDR": "Unified Data Repository",
    "AUSF": "Authentication Server Function",
    "SEAF": "Security Anchor Function",
    "ARPF": "Authentication credential Repository and Processing Function",
    "SUCI": "Subscription Concealed Identifier",
    "SUPI": "Subscription Permanent Identifier",
    "GUTI": "Globally Unique Temporary Identifier",
    "5GC": "5G Core network",
    "5GS": "5G System",
    "AKA": "Authentication and Key Agreement",
    "NSSF": "Network Slice Selection Function",
    "NEF": "Network Exposure Function",
    "AF": "Application Function",
    "DNN": "Data Network Name",
    "PDN": "Packet Data Network",
    "N1": "reference point between UE and AMF",
    "N2": "reference point between (R)AN and AMF",
    "N3": "reference point between (R)AN and UPF",
    "N4": "reference point between SMF and UPF",
    "NRM": "Network Resource Model",
    "IE": "Information Element",
    "TAI": "Tracking Area Identity",
    "PLMN": "Public Land Mobile Network",
    "RAT": "Radio Access Technology",
}

_ACRONYM_RE = re.compile(r"\b([A-Z][A-Za-z0-9\-]{1,9})\b")


def expand_acronyms(text: str) -> str:
    """Return the input text with a parenthetical expansion appended for
    every recognised acronym found, deduplicated and order-preserving. Used
    to enrich a user's query before embedding -- never applied to corpus
    text, which must stay verbatim for citation quoting to be meaningful.
    """
    found: list[str] = []
    seen: set[str] = set()
    for match in _ACRONYM_RE.finditer(text):
        token = match.group(1)
        if token in GLOSSARY and token not in seen:
            seen.add(token)
            found.append(token)
    if not found:
        return text
    expansions = "; ".join(f"{tok} = {GLOSSARY[tok]}" for tok in found)
    return f"{text}\n\n(Acronyms: {expansions})"


def clean_whitespace(text: str) -> str:
    """Collapse the runs of tabs/spaces that Word export leaves behind
    without touching sentence structure -- chunk text should read like
    prose, not like an OOXML dump."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
