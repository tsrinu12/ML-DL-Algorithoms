"""Hybrid retrieval: BM25 sparse + dense vector search.

The pure-Python BM25 lives here so we can rank against keyword-exact
queries (model names, song titles, person names) where dense embeddings
sometimes mis-rank. The dense side lives in `engine.py`.

Final score = alpha * bm25_normalized + (1 - alpha) * dense_cosine.
Reciprocal-rank fusion is also supported as an alternative.

This file: pure Python on dicts/strings, so it's testable without faiss
or any sentence-transformers download.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


_word_re = re.compile(r"[A-Za-z0-9\u0900-\u097F\u0B80-\u0BFF]+")


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in _word_re.findall(text)]


@dataclass
class BM25Doc:
    doc_id: str
    tokens: list[str]


class BM25Index:
    """Standard Okapi BM25.

    Built to be incremental-friendly (add_doc is O(doc_length)) so an
    ingest worker can stream new videos in without a re-index pass.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._docs: dict[str, BM25Doc] = {}
        self._df: Counter[str] = Counter()           # document frequency
        self._total_len: int = 0
        self._lengths: dict[str, int] = {}

    def add_doc(self, doc_id: str, text: str) -> None:
        tokens = tokenize(text)
        self._docs[doc_id] = BM25Doc(doc_id=doc_id, tokens=tokens)
        self._lengths[doc_id] = len(tokens)
        self._total_len += len(tokens)
        # Each unique token contributes once to df
        for t in set(tokens):
            self._df[t] += 1

    def remove_doc(self, doc_id: str) -> None:
        doc = self._docs.pop(doc_id, None)
        if doc is None:
            return
        self._total_len -= self._lengths.pop(doc_id)
        for t in set(doc.tokens):
            self._df[t] -= 1
            if self._df[t] <= 0:
                del self._df[t]

    @property
    def num_docs(self) -> int:
        return len(self._docs)

    @property
    def avg_len(self) -> float:
        return self._total_len / max(self.num_docs, 1)

    def score(self, query: str, doc_id: str) -> float:
        if doc_id not in self._docs:
            return 0.0
        q_terms = tokenize(query)
        doc = self._docs[doc_id]
        if not doc.tokens or not q_terms:
            return 0.0
        tf = Counter(doc.tokens)
        dl = self._lengths[doc_id]
        avgdl = self.avg_len
        N = self.num_docs
        score = 0.0
        for t in q_terms:
            df = self._df.get(t, 0)
            if df == 0:
                continue
            # +1 smoothing on idf to avoid negative scores for very common terms
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
            f = tf.get(t, 0)
            denom = f + self.k1 * (1 - self.b + self.b * dl / max(avgdl, 1))
            if denom == 0:
                continue
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        if not self._docs:
            return []
        scored = [(d, self.score(query, d)) for d in self._docs]
        scored = [(d, s) for d, s in scored if s > 0]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]


def rrf_fuse(
    rankings: list[list[str]],
    *,
    k: int = 60,
    top_k: int = 20,
) -> list[str]:
    """Reciprocal Rank Fusion.

    Given several ranked lists over the same id space, combine them.
    `k` is the standard 60 from the original paper; it down-weights
    items deep in any single ranking. RRF is robust against poorly
    calibrated scores, which makes it the right default when you're
    mixing BM25 + dense without bothering to z-score either.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return [doc_id for doc_id, _ in fused[:top_k]]
