import zlib
from pathlib import Path

import numpy as np
import pytest

from docqa import Config, KnowledgeBase

ROOT = Path(__file__).resolve().parent.parent


class HashingEmbedder:
    """Deterministic bag-of-words embedder so dense retrieval can be tested offline."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in text.lower().split():
                out[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture(scope="session")
def config() -> Config:
    return Config(docs_dir=ROOT / "data" / "docs")


@pytest.fixture(scope="session")
def kb(config) -> KnowledgeBase:
    return KnowledgeBase.build(config)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()
