"""Section- and sentence-aware chunking with overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loaders import RawPage
from .text import split_sentences

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    section: str
    text: str
    page: int | None = None

    @property
    def index_text(self) -> str:
        """Text used for indexing: the section title is repeated into the chunk
        so that a query like "jamstvo" matches a chunk under that heading."""
        return f"{self.section}. {self.text}"


def split_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    """Split markdown-ish text into (title, body) pairs on headings."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [(default_title, text.strip())] if text.strip() else []

    sections: list[tuple[str, str]] = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((default_title, preamble))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            sections.append((match.group(2).strip(), body))
    return sections


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Hard-split a single oversized sentence on word boundaries."""
    parts: list[str] = []
    current = ""
    for word in sentence.split():
        if current and len(current) + 1 + len(word) > max_chars:
            parts.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        parts.append(current)
    return parts


def pack_sentences(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Greedily pack sentences into chunks of at most `max_chars`, carrying the
    trailing sentences (up to `overlap_chars`) into the next chunk."""
    sentences: list[str] = []
    for raw in split_sentences(body):
        sentences.extend(_split_long(raw, max_chars) if len(raw) > max_chars else [raw])

    chunks: list[str] = []
    window: list[str] = []
    size = 0
    for sentence in sentences:
        added = len(sentence) + (1 if window else 0)
        if window and size + added > max_chars:
            chunks.append(" ".join(window))
            # Build the overlap from the tail of the previous window.
            carry: list[str] = []
            carried = 0
            for prev in reversed(window):
                if carried + len(prev) + 1 > overlap_chars:
                    break
                carry.insert(0, prev)
                carried += len(prev) + 1
            window = carry
            size = sum(len(s) for s in window) + max(len(window) - 1, 0)
            added = len(sentence) + (1 if window else 0)
        window.append(sentence)
        size += added
    if window:
        tail = " ".join(window)
        # Avoid emitting a final chunk that is only overlap from the previous one.
        if not chunks or tail not in chunks[-1]:
            chunks.append(tail)
    return chunks


def chunk_pages(pages: list[RawPage], max_chars: int = 600, overlap_chars: int = 120) -> list[Chunk]:
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")
    chunks: list[Chunk] = []
    counters: dict[str, int] = {}
    for page in pages:
        default_title = page.doc if page.page is None else f"{page.doc}, page {page.page}"
        for title, body in split_sections(page.text, default_title):
            for piece in pack_sentences(body, max_chars, overlap_chars):
                n = counters.get(page.doc, 0)
                counters[page.doc] = n + 1
                chunks.append(
                    Chunk(id=f"{page.doc}#{n}", doc=page.doc, section=title, text=piece, page=page.page)
                )
    return chunks
