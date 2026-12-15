"""Text normalisation and tokenisation tuned for Croatian.

Croatian is highly inflected ("popravak", "popravka", "popravku") and users often
type without diacritics ("kosta" instead of "košta"). Two cheap tricks cover most
of that for lexical retrieval:

1. Strip diacritics on both documents and queries.
2. Truncate alphabetic tokens to a fixed prefix (a crude stemmer).
"""

from __future__ import annotations

import re
import unicodedata

# Stored in normalised (diacritic-free, lowercase) form.
STOPWORDS = frozenset(
    {
        "a", "ako", "da", "do", "gdje", "i", "ili", "ima", "je", "kada", "kako",
        "koja", "koje", "koji", "koliko", "li", "me", "mi", "moj", "moje", "na",
        "nas", "o", "od", "po", "s", "sa", "se", "sto", "su", "ta", "to", "u",
        "vas", "za",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace."""
    return [s.strip() for s in _SENTENCE_RE.split(" ".join(text.split())) if s.strip()]


def normalize(text: str) -> str:
    """Lowercase and remove diacritics (c/c, s, z, d for č/ć, š, ž, đ)."""
    text = text.lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def stem(token: str, length: int) -> str:
    """Prefix-truncation stemmer. Numbers and short tokens are left alone."""
    if length > 0 and token.isalpha() and len(token) > length:
        return token[:length]
    return token


def tokenize(text: str, stem_len: int = 0, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t, stem_len) for t in tokens]
