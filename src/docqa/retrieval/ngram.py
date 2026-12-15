"""Character n-gram TF-IDF retriever.

Complements BM25: it tolerates typos ("dijagnostka"), inflection and compound words
because it matches on sub-word fragments instead of whole stems.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..chunking import Chunk
from ..text import tokenize


def _preprocess(text: str) -> str:
    return " ".join(tokenize(text, stem_len=0))


class NgramRetriever:
    name = "ngram"

    def __init__(self, chunks: Sequence[Chunk], ngram_range: tuple[int, int] = (3, 5)):
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            sublinear_tf=True,
            preprocessor=_preprocess,
        )
        self._matrix = self._vectorizer.fit_transform([c.index_text for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        if self._matrix is None:
            return []
        query_vec = self._vectorizer.transform([query])
        sims = (self._matrix @ query_vec.T).toarray().ravel()
        order = np.argsort(-sims, kind="stable")[:k]
        return [(int(i), float(sims[i])) for i in order if sims[i] > 0]
