"""Load .md / .txt / .pdf files into raw pages that the chunker can split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class RawPage:
    doc: str  # file name, used for citations
    text: str
    page: int | None = None  # 1-based page number for PDFs


def load_file(path: Path) -> list[RawPage]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return [RawPage(doc=path.name, text=path.read_text(encoding="utf-8"))]
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(RawPage(doc=path.name, text=text, page=number))
        return pages
    raise ValueError(f"Unsupported file type: {path.suffix}")


def load_directory(directory: Path) -> list[RawPage]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {directory}")
    pages: list[RawPage] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            pages.extend(load_file(path))
    return pages
