"""Retrievers share one tiny interface: `search(query, k) -> [(chunk_index, score)]`."""

from __future__ import annotations

from typing import Protocol

from .bm25 import BM25Retriever
from .dense import DenseRetriever, Embedder, SentenceTransformerEmbedder
from .hybrid import HybridRetriever, reciprocal_rank_fusion
from .ngram import NgramRetriever


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return up to `k` (chunk_index, score) pairs, best first, score > 0 only."""
        ...


__all__ = [
    "BM25Retriever",
    "DenseRetriever",
    "Embedder",
    "HybridRetriever",
    "NgramRetriever",
    "Retriever",
    "SentenceTransformerEmbedder",
    "reciprocal_rank_fusion",
]
