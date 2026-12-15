"""Optional dense (embedding) retriever.

`sentence-transformers` is an optional extra (`pip install -e .[dense]`), so the
embedder is an injectable protocol. That keeps the core install light and lets the
tests run with a deterministic fake embedder.
"""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from ..chunking import Chunk


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, d) array of L2-normalised embeddings."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "Dense retrieval needs the optional extra: pip install -e '.[dense]'"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - needs model download
        vectors = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class DenseRetriever:
    name = "dense"

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, min_score: float = 0.2):
        self._embedder = embedder
        self._min_score = min_score
        self._matrix = embedder.encode([c.index_text for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self._matrix is None:
            return []
        query_vec = self._embedder.encode([query])[0]
        sims = self._matrix @ query_vec
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in order if sims[i] >= self._min_score]
