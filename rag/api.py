"""FastAPI service: POST /ask, POST /ask/stream, POST /ingest, GET /health."""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, Iterator, List, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from rag.llm import LLMError, OllamaClient
from rag.retriever import IndexNotBuilt, Retriever
from rag.service import RagService, ndjson

log = get_logger("rag.api")
app = FastAPI(title="MoSPI RAG", version="1.0.0")
_service: Optional[RagService] = None
_lock = threading.Lock()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    k: Optional[int] = Field(default=None, ge=1, le=20)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.5)


class Citation(BaseModel):
    title: str
    url: str
    date: Optional[str] = None
    category: Optional[str] = None
    score: float
    snippet: str
    chunk_ids: List[str]


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]


class IngestRequest(BaseModel):
    full: bool = False  # True: re-run the whole ETL (SQLite -> chunks -> index), not just re-index


def get_service() -> RagService:
    global _service
    with _lock:
        if _service is None:
            settings = get_settings()
            retriever = Retriever(settings)
            retriever.reload()
            llm = OllamaClient(settings)
            _service = RagService(settings, retriever, llm)
        return _service

@app.on_event("startup")
def _startup() -> None:
    configure_logging(get_settings().log_level)


@app.get("/health")
def health(svc: RagService = Depends(get_service)) -> Dict[str, Any]:
    provider = svc.s.llm_provider.lower()
    model = (
        svc.s.groq_model
        if provider == "groq"
        else svc.s.ollama_model
    )

    return {
        "status": "ok",
        "index_loaded": svc.retriever.loaded,
        "chunks": svc.retriever.size,
        "llm_ready": svc.llm.healthy(),
        "llm_provider": provider,
        "model": model,
        "retrieval_backend": "bm25",
    }

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, svc: RagService = Depends(get_service)) -> Any:
    try:
        result = svc.ask(req.question, req.k, req.temperature)
    except IndexNotBuilt as exc:
        raise HTTPException(503, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
    return {"answer": result.answer, "citations": result.citations}


@app.post("/ask/stream")
def ask_stream(req: AskRequest, svc: RagService = Depends(get_service)) -> StreamingResponse:
    """Newline-delimited JSON events: {"type": "citations"|"token"|"done"|"error", ...}."""

    def gen() -> Iterator[str]:
        try:
            yield from ndjson(svc.ask_stream(req.question, req.k, req.temperature))
        except IndexNotBuilt as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
        except LLMError as exc:
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/ingest")
def ingest(req: IngestRequest = IngestRequest(), svc: RagService = Depends(get_service)) -> Dict[str, Any]:
    """Rebuild the index from data/processed (or the whole ETL with full=true) and hot-reload it."""
    from pipeline.index import build_index
    from pipeline.run import run as run_etl

    settings: Settings = svc.s
    try:
        if req.full:
            run_etl(settings, index=True)
        else:
            build_index(settings)
        chunks = svc.retriever.reload()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"status": "rebuilt", "chunks": chunks}
