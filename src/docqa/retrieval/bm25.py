"""Okapi BM25 implemented from scratch over an inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Sequence

from ..chunking import Chunk
from ..text import tokenize


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75, stem_len: int = 5):
        self._k1 = k1
        self._b = b
        self._stem_len = stem_len

        docs = [tokenize(c.index_text, stem_len) for c in chunks]
        self._term_freqs = [Counter(tokens) for tokens in docs]
        self._lengths = [len(tokens) for tokens in docs]
        self._avg_len = (sum(self._lengths) / len(docs)) if docs else 0.0

        self._postings: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self._term_freqs):
            for term in tf:
                self._postings[term].append(i)

        n = len(docs)
        self._idf = {
            term: math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            for term, ids in self._postings.items()
        }

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self._avg_len:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query, self._stem_len)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i in self._postings[term]:
                tf = self._term_freqs[i][term]
                norm = 1 - self._b + self._b * self._lengths[i] / self._avg_len
                scores[i] += idf * tf * (self._k1 + 1) / (tf + self._k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
