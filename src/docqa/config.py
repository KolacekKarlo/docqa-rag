"""Runtime configuration, overridable through DOCQA_* environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    docs_dir: Path = Path("data/docs")
    # Chunking
    chunk_chars: int = 600
    overlap_chars: int = 120
    # Retrieval
    top_k: int = 4
    candidate_k: int = 20
    stem_len: int = 5
    use_dense: bool = False
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    # Generation
    llm_model: str = "claude-sonnet-5-5"
    max_tokens: int = 600

    @classmethod
    def from_env(cls) -> "Config":
        defaults = cls()
        return cls(
            docs_dir=Path(os.environ.get("DOCQA_DOCS_DIR", str(defaults.docs_dir))),
            chunk_chars=int(os.environ.get("DOCQA_CHUNK_CHARS", defaults.chunk_chars)),
            overlap_chars=int(os.environ.get("DOCQA_OVERLAP_CHARS", defaults.overlap_chars)),
            top_k=int(os.environ.get("DOCQA_TOP_K", defaults.top_k)),
            candidate_k=int(os.environ.get("DOCQA_CANDIDATE_K", defaults.candidate_k)),
            stem_len=int(os.environ.get("DOCQA_STEM_LEN", defaults.stem_len)),
            use_dense=_env_bool("DOCQA_DENSE", defaults.use_dense),
            embed_model=os.environ.get("DOCQA_EMBED_MODEL", defaults.embed_model),
            llm_model=os.environ.get("DOCQA_LLM_MODEL", defaults.llm_model),
            max_tokens=int(os.environ.get("DOCQA_MAX_TOKENS", defaults.max_tokens)),
        )
