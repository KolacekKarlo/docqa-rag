from docqa.evaluation import DEFAULT_VARIANTS, evaluate_kb, format_table, load_questions, run_variants

from conftest import ROOT


def test_default_hybrid_meets_a_quality_floor(config):
    """Regression guard: a refactor that hurts retrieval should fail CI."""
    questions = load_questions(ROOT / "eval" / "questions.json")
    results = dict((v.name, m) for v, m in run_variants(config, questions))
    hybrid = results["Hybrid (BM25 + n-gram, RRF)"]
    assert hybrid.hit_at_3 >= 0.9
    assert hybrid.mrr >= 0.85


def test_evaluate_kb_scores_hits_and_misses(kb):
    questions = [
        {"question": "Koliko košta dijagnostika kvara?", "must_contain": "15 EUR"},
        {"question": "Koliko košta dijagnostika kvara?", "must_contain": "ovo se ne pojavljuje nigdje"},
    ]
    metrics = evaluate_kb(kb, questions)
    assert metrics.n == 2
    assert metrics.hit_at_3 == 0.5
    assert metrics.mrr == 0.5
    assert len(metrics.misses) == 1


def test_format_table_has_one_row_per_variant(config):
    questions = load_questions(ROOT / "eval" / "questions.json")[:5]
    table = format_table(run_variants(config, questions))
    assert len(table.splitlines()) == 2 + len(DEFAULT_VARIANTS)
