import pytest

from docqa.chunking import chunk_pages, pack_sentences, split_sections
from docqa.loaders import RawPage


def test_split_sections_on_headings():
    text = "# Naslov\n\nUvod.\n\n## Prvi\nTekst prvi.\n\n## Drugi\nTekst drugi."
    assert split_sections(text, "doc.md") == [
        ("Naslov", "Uvod."),
        ("Prvi", "Tekst prvi."),
        ("Drugi", "Tekst drugi."),
    ]


def test_split_sections_without_headings_uses_default_title():
    assert split_sections("Samo tekst.", "doc.md") == [("doc.md", "Samo tekst.")]


def test_split_sections_keeps_preamble_before_first_heading():
    sections = split_sections("Preambula.\n\n# A\nTekst.", "doc.md")
    assert sections[0] == ("doc.md", "Preambula.")


def test_chunks_respect_max_size_and_overlap():
    body = " ".join(f"Rečenica broj {i} govori o nečemu." for i in range(30))
    chunks = pack_sentences(body, max_chars=200, overlap_chars=60)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Each chunk starts with a sentence the previous chunk ended with.
    for prev, nxt in zip(chunks, chunks[1:]):
        first_sentence = nxt.split(". ")[0].rstrip(".")
        assert first_sentence in prev


def test_oversized_sentence_is_hard_split():
    chunks = pack_sentences("riječ " * 100, max_chars=80, overlap_chars=10)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)


def test_small_section_is_a_single_chunk_with_metadata():
    pages = [RawPage(doc="a.md", text="# Jamstvo\nJamstvo traje 12 mjeseci.")]
    (chunk,) = chunk_pages(pages)
    assert (chunk.doc, chunk.section, chunk.id) == ("a.md", "Jamstvo", "a.md#0")
    assert chunk.index_text.startswith("Jamstvo. ")


def test_pdf_pages_are_labelled_with_page_numbers():
    chunks = chunk_pages([RawPage(doc="x.pdf", text="Tekst stranice.", page=3)])
    assert chunks[0].page == 3
    assert chunks[0].section == "x.pdf, page 3"


def test_chunk_ids_are_unique():
    pages = [RawPage(doc="a.md", text="# A\n" + "Rečenica jedan. " * 80)]
    chunks = chunk_pages(pages, max_chars=100, overlap_chars=20)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)) > 1


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages([RawPage(doc="a.md", text="x")], max_chars=100, overlap_chars=100)
