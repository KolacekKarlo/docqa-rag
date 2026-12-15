"""Retrieval evaluation: hit@k and MRR against a small labelled question set.

A retrieved chunk counts as correct when it contains the question's `must_contain`
phrase (compared after normalisation). This measures the retriever only, with no
LLM involved, so it is deterministic, free and fast enough to run in CI.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from .config import Config
from .pipeline import KnowledgeBase
from .text import normalize


@dataclass(frozen=True)
class Variant:
    name: str
    retrievers: tuple[str, ...]
    stem_len: int


DEFAULT_VARIANTS = (
    Variant("BM25, no stemming", ("bm25",), 0),
    Variant("BM25, prefix-5 stemming", ("bm25",), 5),
    Variant("Char n-gram TF-IDF", ("ngram",), 5),
    Variant("Hybrid (BM25 + n-gram, RRF)", ("bm25", "ngram"), 5),
)


@dataclass(frozen=True)
class Metrics:
    n: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    misses: tuple[str, ...]  # questions whose gold chunk was not in the top 3


def load_questions(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate_kb(kb: KnowledgeBase, questions: list[dict], depth: int = 10) -> Metrics:
    hit1 = hit3 = 0
    reciprocal = 0.0
    misses: list[str] = []
    for item in questions:
        gold = normalize(item["must_contain"])
        sources = kb.search(item["question"], depth)
        rank = next((s.n for s in sources if gold in normalize(s.text)), None)
        if rank is not None:
            reciprocal += 1 / rank
            hit1 += rank <= 1
            hit3 += rank <= 3
        if rank is None or rank > 3:
            misses.append(item["question"])
    n = len(questions)
    return Metrics(n, hit1 / n, hit3 / n, reciprocal / n, tuple(misses))


def run_variants(
    config: Config, questions: list[dict], variants=DEFAULT_VARIANTS
) -> list[tuple[Variant, Metrics]]:
    results = []
    for variant in variants:
        cfg = replace(config, stem_len=variant.stem_len)
        kb = KnowledgeBase.build(cfg, retrievers=variant.retrievers)
        results.append((variant, evaluate_kb(kb, questions)))
    return results


def format_table(results: list[tuple[Variant, Metrics]]) -> str:
    lines = ["| Retriever | hit@1 | hit@3 | MRR |", "|---|---|---|---|"]
    for variant, m in results:
        lines.append(f"| {variant.name} | {m.hit_at_1:.2f} | {m.hit_at_3:.2f} | {m.mrr:.3f} |")
    return "\n".join(lines)
