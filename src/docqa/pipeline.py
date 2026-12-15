"""Knowledge base (index) and the end-to-end RAG pipeline."""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .chunking import Chunk, chunk_pages
from .config import Config
from .generation import Answerer, AnswerError, ClaudeAnswerer, ExtractiveAnswerer
from .loaders import RawPage, load_directory
from .retrieval import (
    BM25Retriever,
    DenseRetriever,
    Embedder,
    HybridRetriever,
    NgramRetriever,
    SentenceTransformerEmbedder,
)

NO_CONTEXT_MESSAGE = (
    "Nema relevantnih odlomaka u dokumentima. / No relevant passages found in the documents."
)


@dataclass(frozen=True)
class Source:
    n: int  # 1-based citation number
    doc: str
    section: str
    page: int | None
    score: float
    text: str


@dataclass
class Answer:
    question: str
    text: str
    sources: list[Source]
    mode: str  # "claude" | "extractive" | "no_context"
    warning: str | None = None


class KnowledgeBase:
    """Chunks plus a retriever. Knows nothing about generation."""

    def __init__(self, chunks: Sequence[Chunk], retriever):
        self.chunks = list(chunks)
        self._retriever = retriever

    @classmethod
    def build(
        cls,
        config: Config,
        retrievers: Sequence[str] | None = None,
        embedder: Embedder | None = None,
        pages: Sequence[RawPage] | None = None,
    ) -> "KnowledgeBase":
        if retrievers is None:
            retrievers = ("bm25", "ngram", "dense") if config.use_dense else ("bm25", "ngram")
        pages = list(pages) if pages is not None else load_directory(config.docs_dir)
        chunks = chunk_pages(pages, config.chunk_chars, config.overlap_chars)
        if not chunks:
            raise ValueError(f"No indexable text found in {config.docs_dir}")

        built = []
        for name in retrievers:
            if name == "bm25":
                built.append(BM25Retriever(chunks, stem_len=config.stem_len))
            elif name == "ngram":
                built.append(NgramRetriever(chunks))
            elif name == "dense":
                embedder = embedder or SentenceTransformerEmbedder(config.embed_model)
                built.append(DenseRetriever(chunks, embedder))
            else:
                raise ValueError(f"Unknown retriever: {name!r}")
        retriever = built[0] if len(built) == 1 else HybridRetriever(built, candidate_k=config.candidate_k)
        return cls(chunks, retriever)

    def search(self, query: str, k: int) -> list[Source]:
        hits = self._retriever.search(query, k)
        return [
            Source(
                n=rank,
                doc=self.chunks[idx].doc,
                section=self.chunks[idx].section,
                page=self.chunks[idx].page,
                score=round(score, 4),
                text=self.chunks[idx].text,
            )
            for rank, (idx, score) in enumerate(hits, start=1)
        ]

    def document_stats(self) -> dict[str, int]:
        return dict(sorted(Counter(c.doc for c in self.chunks).items()))


@dataclass
class RagPipeline:
    knowledge_base: KnowledgeBase
    answerer: Answerer
    config: Config = field(default_factory=Config)

    @classmethod
    def from_config(cls, config: Config | None = None, answerer: Answerer | None = None) -> "RagPipeline":
        config = config or Config.from_env()
        kb = KnowledgeBase.build(config)
        if answerer is None:
            if os.environ.get("ANTHROPIC_API_KEY"):
                answerer = ClaudeAnswerer(config.llm_model, config.max_tokens)
            else:
                answerer = ExtractiveAnswerer(config.stem_len)
        return cls(kb, answerer, config)

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        sources = self.knowledge_base.search(question, top_k or self.config.top_k)
        if not sources:
            return Answer(question, NO_CONTEXT_MESSAGE, [], "no_context")
        try:
            text = self.answerer.answer(question, sources)
            return Answer(question, text, sources, self.answerer.mode)
        except AnswerError as exc:
            fallback = ExtractiveAnswerer(self.config.stem_len)
            return Answer(
                question,
                fallback.answer(question, sources),
                sources,
                fallback.mode,
                warning=f"{exc}. Showing extracted passages instead.",
            )
