"""docqa: a small, dependency-light RAG pipeline for question answering over documents."""

from .config import Config
from .pipeline import Answer, KnowledgeBase, RagPipeline, Source

__all__ = ["Answer", "Config", "KnowledgeBase", "RagPipeline", "Source"]
__version__ = "0.1.0"
