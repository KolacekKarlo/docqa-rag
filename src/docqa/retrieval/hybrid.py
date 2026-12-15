"""Hybrid retrieval via Reciprocal Rank Fusion (RRF).

RRF only uses ranks, so it can combine retrievers whose raw scores live on
completely different scales (BM25 scores vs. cosine similarities) without any
score calibration.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    weights: Sequence[float] | None = None,
    k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse several best-first rankings of item ids into one (id, score) list."""
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    scores: dict[int, float] = defaultdict(float)
    for weight, ranking in zip(weights, rankings):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence, weights: Sequence[float] | None = None,
                 candidate_k: int = 20, rrf_k: int = 60):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self._retrievers = list(retrievers)
        self._weights = weights
        self._candidate_k = candidate_k
        self._rrf_k = rrf_k

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        rankings = [
            [idx for idx, _ in retriever.search(query, self._candidate_k)]
            for retriever in self._retrievers
        ]
        return reciprocal_rank_fusion(rankings, self._weights, self._rrf_k)[:k]
