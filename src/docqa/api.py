"""FastAPI app: JSON API plus a single-page chat UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Config
from .pipeline import RagPipeline

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=10)


class SourceOut(BaseModel):
    n: int
    doc: str
    section: str
    page: int | None
    score: float
    text: str


class AnswerOut(BaseModel):
    question: str
    text: str
    mode: str
    warning: str | None
    sources: list[SourceOut]


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    """App factory. Pass a pipeline to inject one (tests); otherwise it is built
    from DOCQA_* environment variables at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.pipeline is None:
            app.state.pipeline = RagPipeline.from_config(Config.from_env())
        yield

    app = FastAPI(title="docqa", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = pipeline

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def health(request: Request) -> dict:
        p: RagPipeline = request.app.state.pipeline
        return {"status": "ok", "mode": p.answerer.mode, "chunks": len(p.knowledge_base.chunks)}

    @app.get("/api/documents")
    def documents(request: Request) -> dict[str, int]:
        """Document name -> number of indexed chunks."""
        return request.app.state.pipeline.knowledge_base.document_stats()

    @app.post("/api/ask", response_model=AnswerOut)
    def ask(body: AskRequest, request: Request) -> AnswerOut:
        answer = request.app.state.pipeline.ask(body.question.strip(), body.top_k)
        return AnswerOut(
            question=answer.question,
            text=answer.text,
            mode=answer.mode,
            warning=answer.warning,
            sources=[SourceOut(**vars(s)) for s in answer.sources],
        )

    return app


app = create_app()
