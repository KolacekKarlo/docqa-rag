import re

import pytest
from fastapi.testclient import TestClient

from docqa import RagPipeline
from docqa.api import STATIC_DIR, create_app
from docqa.generation import ExtractiveAnswerer


@pytest.fixture
def client(kb, config):
    return TestClient(create_app(RagPipeline(kb, ExtractiveAnswerer(), config)))


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["mode"] == "extractive"
    assert body["chunks"] > 0


def test_documents_lists_chunk_counts(client):
    docs = client.get("/api/documents").json()
    assert "cjenik.md" in docs


def test_ask_returns_answer_with_cited_sources(client):
    response = client.post("/api/ask", json={"question": "Koliko košta dijagnostika kvara?"})
    assert response.status_code == 200
    body = response.json()
    assert "15 EUR" in body["text"]
    assert body["mode"] == "extractive"
    assert body["sources"][0]["doc"] == "cjenik.md"
    assert set(body["sources"][0]) == {"n", "doc", "section", "page", "score", "text"}


def test_ask_honours_top_k(client):
    body = client.post("/api/ask", json={"question": "popravak", "top_k": 1}).json()
    assert len(body["sources"]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * 501},
        {"question": "ok", "top_k": 0},
        {"question": "ok", "top_k": 11},
        {},
    ],
)
def test_ask_validates_input(client, payload):
    assert client.post("/api/ask", json=payload).status_code == 422


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_ui_never_writes_untrusted_text_as_html():
    """Guard against XSS: answers and sources must be rendered with textContent."""
    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"\.(innerHTML|outerHTML)\s*\+?=|insertAdjacentHTML|document\.write", page)
