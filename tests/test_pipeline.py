from docqa import RagPipeline
from docqa.generation import AnswerError, ExtractiveAnswerer
from docqa.pipeline import NO_CONTEXT_MESSAGE, KnowledgeBase


class FailingAnswerer:
    mode = "claude"

    def answer(self, question, sources):
        raise AnswerError("Anthropic API error: APIConnectionError")


class RecordingAnswerer:
    mode = "claude"

    def __init__(self):
        self.seen = None

    def answer(self, question, sources):
        self.seen = (question, list(sources))
        return "odgovor [1]"


def test_end_to_end_extractive_answer(kb, config):
    pipeline = RagPipeline(kb, ExtractiveAnswerer(), config)
    answer = pipeline.ask("Koliko košta dijagnostika kvara?")
    assert "15 EUR" in answer.text
    assert answer.mode == "extractive"
    assert answer.sources[0].doc == "cjenik.md"
    assert [s.n for s in answer.sources] == list(range(1, len(answer.sources) + 1))


def test_top_k_is_respected(kb, config):
    pipeline = RagPipeline(kb, ExtractiveAnswerer(), config)
    assert len(pipeline.ask("popravak", top_k=2).sources) == 2


def test_answerer_receives_ranked_sources(kb, config):
    recorder = RecordingAnswerer()
    answer = RagPipeline(kb, recorder, config).ask("Koliko traje jamstvo?")
    question, sources = recorder.seen
    assert question == "Koliko traje jamstvo?"
    assert sources[0].doc == "jamstvo.md"
    assert answer.mode == "claude"
    assert answer.warning is None


def test_no_relevant_passages_skips_the_answerer(kb, config):
    recorder = RecordingAnswerer()
    answer = RagPipeline(kb, recorder, config).ask("qqqq zzzz")
    assert answer.mode == "no_context"
    assert answer.text == NO_CONTEXT_MESSAGE
    assert answer.sources == []
    assert recorder.seen is None


def test_llm_failure_falls_back_to_extractive_with_warning(kb, config):
    answer = RagPipeline(kb, FailingAnswerer(), config).ask("Koliko košta dijagnostika kvara?")
    assert answer.mode == "extractive"
    assert "15 EUR" in answer.text
    assert "APIConnectionError" in answer.warning


def test_from_config_uses_extractive_without_api_key(config, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert RagPipeline.from_config(config).answerer.mode == "extractive"


def test_from_config_uses_claude_when_key_is_set(config, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert RagPipeline.from_config(config).answerer.mode == "claude"


def test_dense_retriever_can_be_added_with_an_embedder(config, embedder):
    kb = KnowledgeBase.build(config, retrievers=("bm25", "ngram", "dense"), embedder=embedder)
    assert kb.search("jamstvo reklamacija", 3)


def test_document_stats_count_chunks_per_file(kb):
    stats = kb.document_stats()
    assert set(stats) == {
        "cjenik.md",
        "jamstvo.md",
        "narudzbe-i-preuzimanje.md",
        "privatnost.md",
        "radno-vrijeme-i-kontakt.md",
    }
    assert all(count >= 1 for count in stats.values())
