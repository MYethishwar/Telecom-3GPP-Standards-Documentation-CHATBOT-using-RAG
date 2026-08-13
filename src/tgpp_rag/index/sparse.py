"""A from-scratch BM25 sparse-vector encoder.

Dense embeddings are excellent at "what is this text about" and weak at
exact-token matching -- a query for "AMF" can retrieve passages about
mobility management in general while missing the one clause that spells
out "AMF" verbatim next to the number the user actually needs. BM25 fixes
exactly that failure mode, which is why it runs as a second retrieval arm
fused with dense search rather than being skipped in favour of a fancier
learned sparse model (SPLADE, etc.) -- classic BM25 needs no training data,
is fully deterministic, and is easy to reason about when a citation looks
wrong: you can compute its score by hand.

This is a corpus-statistics model, not a stateless function: term IDF and
average document length are properties of the whole indexed corpus, so the
encoder must be *fit* once over every chunk before it can *encode* any of
them consistently. `fit()` builds the vocabulary and document-frequency
table; `encode_document` / `encode_query` use asymmetric BM25 weighting,
matching the standard Robertson/Sparck-Jones formulation.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9\-]*")

# BM25 standard defaults (Robertson & Zaragoza, 2009) -- k1 controls term
# frequency saturation, b controls document-length normalisation. These are
# the values BM25 is almost always run with; there's no corpus-specific
# reason to deviate for 3GPP prose, which doesn't have unusually skewed
# document lengths once chunked to the sizes in `ingest/chunker.py`.
K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


@dataclass
class SparseVector:
    indices: list[int]
    values: list[float]


class BM25Encoder:
    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.doc_freq: Counter[str] = Counter()
        self.n_docs: int = 0
        self.avg_doc_len: float = 0.0
        self._fitted = False

    def fit(self, documents: list[str]) -> None:
        total_len = 0
        for doc in documents:
            tokens = set(tokenize(doc))
            total_len += len(tokenize(doc))
            for tok in tokens:
                self.doc_freq[tok] += 1
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
        self.n_docs = len(documents)
        self.avg_doc_len = total_len / max(self.n_docs, 1)
        self._fitted = True

    def _idf(self, token: str) -> float:
        df = self.doc_freq.get(token, 0)
        # +1 smoothing keeps IDF finite (and non-negative) for terms that
        # appear in every document, and for terms seen at fit time with df=0
        # guarded against -- this is the standard BM25 IDF variant.
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def encode_document(self, text: str) -> SparseVector:
        if not self._fitted:
            raise RuntimeError("BM25Encoder.fit() must be called before encoding")
        tokens = tokenize(text)
        tf = Counter(tokens)
        doc_len = len(tokens)
        indices, values = [], []
        for tok, freq in tf.items():
            if tok not in self.vocab:
                continue
            idf = self._idf(tok)
            denom = freq + K1 * (1 - B + B * doc_len / max(self.avg_doc_len, 1e-9))
            weight = idf * (freq * (K1 + 1)) / max(denom, 1e-9)
            if weight > 0:
                indices.append(self.vocab[tok])
                values.append(weight)
        return SparseVector(indices=indices, values=values)

    def encode_query(self, text: str) -> SparseVector:
        """Queries use raw IDF weighting (no term-frequency saturation) --
        the asymmetric half of BM25 that treats a query as a short bag of
        important terms rather than a scorable document in its own right.
        """
        if not self._fitted:
            raise RuntimeError("BM25Encoder.fit() must be called before encoding")
        tokens = set(tokenize(text))
        indices, values = [], []
        for tok in tokens:
            if tok not in self.vocab:
                continue
            idf = self._idf(tok)
            if idf > 0:
                indices.append(self.vocab[tok])
                values.append(idf)
        return SparseVector(indices=indices, values=values)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.vocab,
            "doc_freq": dict(self.doc_freq),
            "n_docs": self.n_docs,
            "avg_doc_len": self.avg_doc_len,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BM25Encoder:
        payload = json.loads(path.read_text(encoding="utf-8"))
        encoder = cls()
        encoder.vocab = payload["vocab"]
        encoder.doc_freq = Counter(payload["doc_freq"])
        encoder.n_docs = payload["n_docs"]
        encoder.avg_doc_len = payload["avg_doc_len"]
        encoder._fitted = True
        return encoder
