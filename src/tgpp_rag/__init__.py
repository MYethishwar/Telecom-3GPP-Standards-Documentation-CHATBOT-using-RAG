"""tgpp_rag: grounded question answering over 3GPP standards.

The package is organised by pipeline stage rather than by layer, because
that's how the system is actually reasoned about and debugged:

    ingest        raw spec documents -> clause-tagged chunks
    index         chunks -> dense + sparse vectors in Qdrant
    retrieval     query -> ranked, filtered evidence
    generation    query + evidence -> cited draft answer
    verification  draft answer -> grounded / partial / abstain
    service       HTTP surface tying the above together

Each stage only depends on `domain` (shared types) and the stages before it.
`service` is the only layer allowed to import across all of them.
"""

__version__ = "0.1.0"
