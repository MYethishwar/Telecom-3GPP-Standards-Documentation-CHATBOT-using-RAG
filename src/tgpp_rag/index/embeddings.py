"""Dense embedding and cross-encoder reranking, both local and free.

Using a hosted embedding API would mean every retrieval call leaves the
process and costs money; BGE runs on-device, is deterministic across runs
(same input -> same vector, always -- useful for reproducing an eval
result), and is one of the strongest open retrieval models at this size.

Instruction prefixing matters here and is easy to get backwards: BGE was
trained asymmetrically -- queries get an instruction prefix, passages don't.
Embedding a passage with the query prefix (or vice versa) doesn't error,
it just quietly degrades retrieval quality, which is why `embed_query` and
`embed_passages` are two distinct methods rather than one with a flag
someone can forget to set.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from tgpp_rag.settings import Settings, get_settings

_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class DenseEmbedder:
    """Wraps a `SentenceTransformer` bi-encoder with BGE's asymmetric
    query/passage convention baked in, so call sites can't apply the wrong
    one by accident."""

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        self.model = SentenceTransformer(settings.models.embedding, device=settings.models.device)
        self.dim = settings.models.embedding_dim

    def embed_query(self, text: str) -> list[float]:
        # `sentence_transformers` ships no type stubs (see the mypy
        # override in pyproject.toml), so `.encode()` and `.tolist()` both
        # type as `Any` here -- there's nothing for `warn_return_any` to
        # even flag without stubs to compare against.
        vec = self.model.encode(_BGE_QUERY_INSTRUCTION + text, normalize_embeddings=True)
        return vec.tolist()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs: np.ndarray = self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=len(texts) > 64
        )
        return vecs.tolist()


class Reranker:
    """Cross-encoder reranker: scores a (query, passage) pair jointly rather
    than comparing two independently-computed vectors, which is why it's
    slower but meaningfully more accurate than the bi-encoder at the top of
    the funnel -- exactly why it runs only on the ~24 dense+sparse
    candidates, not the whole corpus."""

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        self.model = CrossEncoder(settings.models.reranker, device=settings.models.device)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        scores = self.model.predict(pairs)
        return [_sigmoid(float(s)) for s in scores]


class EntailmentScorer:
    """NLI cross-encoder used by the verification gate's mechanical+local
    layer (see `verification/entailment.py`) to check whether a generated
    claim is actually entailed by the chunk it cites, independent of
    whatever the LLM asserted about its own output."""

    def __init__(self, settings: Settings | None = None) -> None:
        settings = settings or get_settings()
        self.model = CrossEncoder(settings.models.nli, device=settings.models.device)
        # cross-encoder/nli-deberta-v3-base label order: contradiction, entailment, neutral
        self._entailment_index = 1

    def entailment_probability(self, premise: str, hypothesis: str) -> float:
        logits = self.model.predict([(premise, hypothesis)])[0]
        probs = _softmax(logits)
        return float(probs[self._entailment_index])


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


@lru_cache
def get_dense_embedder() -> DenseEmbedder:
    """Process-wide singleton -- loading BGE from disk takes real time and
    holds real memory, so every call site shares one instance instead of
    each retrieval request paying the load cost."""
    return DenseEmbedder()


@lru_cache
def get_reranker() -> Reranker:
    return Reranker()


@lru_cache
def get_entailment_scorer() -> EntailmentScorer:
    return EntailmentScorer()
