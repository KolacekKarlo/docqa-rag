import pytest

from docqa.chunking import chunk_pages
from docqa.loaders import RawPage
from docqa.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    NgramRetriever,
    reciprocal_rank_fusion,
)


@pytest.fixture
def chunks(kb):
    return kb.chunks


def top_doc(retriever, chunks, query):
    hits = retriever.search(query, 1)
    return chunks[hits[0][0]].doc if hits else None


def test_bm25_finds_the_right_document(chunks):
    bm25 = BM25Retriever(chunks)
    assert top_doc(bm25, chunks, "koliko traje jamstvo") == "jamstvo.md"
    assert top_doc(bm25, chunks, "radno vrijeme subotom") == "radno-vrijeme-i-kontakt.md"


def test_bm25_ignores_diacritics_and_inflection(chunks):
    bm25 = BM25Retriever(chunks)
    with_marks = bm25.search("cijena zamjene ležajeva", 3)
    without = bm25.search("cijena zamjene lezajeva", 3)
    assert with_marks == without


def test_bm25_returns_nothing_for_unknown_terms(chunks):
    assert BM25Retriever(chunks).search("kvantna kromodinamika", 3) == []


def test_bm25_empty_corpus():
    assert BM25Retriever([]).search("bilo što", 3) == []


def test_ngram_tolerates_typos(chunks):
    ngram = NgramRetriever(chunks)
    assert top_doc(ngram, chunks, "dijagnostka kvara") == "cjenik.md"


def test_ngram_scores_are_sorted_and_positive(chunks):
    hits = NgramRetriever(chunks).search("jamstvo reklamacija", 5)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_reciprocal_rank_fusion_prefers_items_ranked_high_by_both():
    fused = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert [item for item, _ in fused][:2] == [1, 2] or [item for item, _ in fused][:2] == [2, 1]
    assert {item for item, _ in fused} == {1, 2, 3, 4}
    # An item both rankers like beats one only a single ranker likes.
    assert dict(fused)[1] > dict(fused)[3]


def test_rrf_weights_shift_the_outcome():
    assert reciprocal_rank_fusion([[1], [2]], weights=[2.0, 1.0])[0][0] == 1
    assert reciprocal_rank_fusion([[1], [2]], weights=[1.0, 2.0])[0][0] == 2


def test_rrf_rejects_mismatched_weights():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[1], [2]], weights=[1.0])


def test_hybrid_combines_retrievers(chunks):
    hybrid = HybridRetriever([BM25Retriever(chunks), NgramRetriever(chunks)])
    assert top_doc(hybrid, chunks, "reklamacija jamstvo") == "jamstvo.md"
    assert len(hybrid.search("popravak", 3)) <= 3


def test_hybrid_requires_a_retriever():
    with pytest.raises(ValueError):
        HybridRetriever([])


def test_dense_retriever_with_injected_embedder(embedder):
    pages = [
        RawPage("a.md", "# A\nmacka spava na kauču"),
        RawPage("b.md", "# B\nračunalo koristi procesor i memoriju"),
    ]
    chunks = chunk_pages(pages)
    dense = DenseRetriever(chunks, embedder, min_score=0.1)
    hits = dense.search("macka kauču", 2)
    assert chunks[hits[0][0]].doc == "a.md"
