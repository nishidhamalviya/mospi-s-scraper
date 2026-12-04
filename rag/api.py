"""FastAPI service: POST /ask, POST /ask/stream, POST /ingest, GET /health.

Run with ONE worker (each worker is a separate process with its own index copy):
    uvicorn rag.api:app --host 0.0.0.0 --port $PORT --workers 1
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from common.config import Settings, get_settings
from common.logging import configure_logging, get_logger
from common.memory import release_memory, rss_mb
from rag.llm import LLMError, OllamaClient
from rag.retriever import IndexNotBuilt, Retriever
from rag.service import RagService, ndjson

log = get_logger("rag.api")
PROJECT_ROOT = Path(__file__).resolve().parents[1]

_service: Optional[RagService] = None
_lock = threading.Lock()
_ingest_lock = threading.Lock()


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
    pages: List[int] = Field(default_factory=list)


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]


class IngestRequest(BaseModel):
    full: bool = False  # True: re-run the whole ETL (SQLite -> chunks -> index), not just re-index


def _build_service(settings: Settings) -> RagService:
    retriever = Retriever(settings)
    try:
        retriever.load()
    except IndexNotBuilt as exc:  # keep serving /health and /ingest; /ask answers 503 until fixed
        log.error("index_not_loaded", extra={"reason": str(exc)})
    return RagService(settings, retriever, OllamaClient(settings))


def get_service() -> RagService:
    global _service
    if _service is None:
        with _lock:
            if _service is None:
                _service = _build_service(get_settings())
    return _service


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    svc = get_service()  # load the index before the first request instead of during it
    if hasattr(svc.llm, "healthy"):
        threading.Thread(target=svc.llm.healthy, name="llm-health", daemon=True).start()
    log.info(
        "startup_complete",
        extra={"chunks": svc.retriever.size, "rss_mb": rss_mb(), "llm_provider": settings.llm_provider},
    )
    yield
    close = getattr(svc.llm, "close", None)
    if callable(close):
        close()


app = FastAPI(title="MoSPI RAG", version="1.1.0", lifespan=lifespan)


def _llm_http_error(exc: LLMError) -> HTTPException:
    kind = getattr(exc, "kind", "upstream")
    if kind == "not_configured":
        return HTTPException(503, str(exc))
    if kind == "rate_limited":
        retry = int(round(getattr(exc, "retry_after", None) or 10))
        return HTTPException(429, str(exc), headers={"Retry-After": str(max(1, retry))})
    if kind == "timeout":
        return HTTPException(504, str(exc))
    return HTTPException(502, str(exc))


def _llm_status(svc: RagService) -> Dict[str, Any]:
    llm = svc.llm
    ready: Optional[bool]
    try:
        ready = bool(llm.healthy())
    except Exception:  # noqa: BLE001 - health must never fail because of the LLM
        ready = False
    return {
        "llm_ready": ready,
        "llm_configured": bool(getattr(llm, "configured", True)),
        "llm_error": getattr(llm, "config_error", None),
    }


@app.get("/")
def root() -> Dict[str, str]:
    return {"service": "MoSPI RAG", "health": "/health", "docs": "/docs"}


@app.get("/health")
def health(svc: RagService = Depends(get_service)) -> Dict[str, Any]:
    """Liveness + readiness info. Always 200 while the process is up; ``status`` says if it can answer.

    The LLM probe result is cached (LLM_HEALTH_CACHE_SECONDS), so health checks never hammer Groq.
    """
    provider = svc.s.llm_provider.lower()
    model = svc.s.groq_model if provider == "groq" else svc.s.ollama_model
    retriever = svc.retriever
    return {
        "status": "ok" if retriever.loaded else "degraded",
        "index_loaded": retriever.loaded,
        "chunks": retriever.size,
        "index_version": getattr(retriever, "meta", {}).get("dir"),
        "index_error": getattr(retriever, "last_error", None),
        **_llm_status(svc),
        "llm_provider": provider,
        "model": model,
        "retrieval_backend": "bm25",
        "ingest_enabled": svc.s.ingest_allowed,
        "rss_mb": rss_mb(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, svc: RagService = Depends(get_service)) -> Any:
    try:
        result = svc.ask(req.question, req.k, req.temperature)
    except IndexNotBuilt as exc:
        raise HTTPException(503, str(exc)) from exc
    except LLMError as exc:
        log.warning("llm_error", extra={"kind": getattr(exc, "kind", None), "error": str(exc)})
        raise _llm_http_error(exc) from exc
    return {"answer": result.answer, "citations": result.citations}


@app.post("/ask/stream")
def ask_stream(req: AskRequest, svc: RagService = Depends(get_service)) -> StreamingResponse:
    """Newline-delimited JSON events: {"type": "citations"|"token"|"done"|"error", ...}.

    Retrieval runs before the response starts, so a missing index is a real 503 (not a 200 with an error
    event). Errors after streaming began (LLM failures) arrive as an ``error`` event.
    """
    events = svc.ask_stream(req.question, req.k, req.temperature)
    try:
        first = next(events)
    except StopIteration:
        first = None
    except IndexNotBuilt as exc:
        raise HTTPException(503, str(exc)) from exc
    except LLMError as exc:
        raise _llm_http_error(exc) from exc

    def gen() -> Iterator[str]:
        if first is not None:
            yield from ndjson(iter([first]))
        try:
            yield from ndjson(events)
        except (IndexNotBuilt, LLMError) as exc:
            log.warning("stream_error", extra={"error": str(exc)})
            yield json.dumps({"type": "error", "detail": str(exc)}) + "\n"
        except Exception as exc:  # noqa: BLE001 - never cut a stream without telling the client
            log.exception("stream_failed")
            yield json.dumps({"type": "error", "detail": f"internal error: {exc.__class__.__name__}"}) + "\n"
        finally:
            close = getattr(events, "close", None)  # closes the upstream LLM connection on disconnect
            if callable(close):
                close()

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _check_ingest_token(
    settings: Settings, x_ingest_token: Optional[str], authorization: Optional[str]
) -> None:
    expected = settings.ingest_token.strip()
    if not expected:
        return
    supplied = x_ingest_token or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:]
    if not secrets.compare_digest(supplied.strip().encode(), expected.encode()):
        raise HTTPException(401, "invalid or missing ingest token")


def _run_child(module: str, settings: Settings) -> Dict[str, Any]:
    """Run an ETL/index step in a separate process so its memory is fully returned to the OS afterwards
    and the API keeps its own footprint (~110 MB) while the child peaks at ~250 MB."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PROJECT_ROOT), env.get("PYTHONPATH", "")) if p)
    env["DATA_DIR"] = str(Path(settings.data_dir).resolve())  # index exactly what this process serves
    env.setdefault("MALLOC_ARENA_MAX", "2")
    started = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", module],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=settings.ingest_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, f"{module} timed out after {settings.ingest_timeout_seconds:.0f}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-15:]
        log.error(
            "ingest_child_failed", extra={"module": module, "returncode": proc.returncode, "tail": tail}
        )
        raise HTTPException(409, f"{module} failed (exit {proc.returncode}): " + " | ".join(tail)[-1500:])
    return {"module": module, "seconds": round(time.time() - started, 1)}


@app.post("/ingest")
def ingest(
    req: IngestRequest = IngestRequest(),
    svc: RagService = Depends(get_service),
    x_ingest_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Any:
    """Rebuild the index from data/processed (or the whole ETL with full=true) and hot-reload it."""
    settings: Settings = svc.s
    if not settings.ingest_allowed:
        raise HTTPException(
            501,
            "ingest is disabled on this deployment (serverless: read-only filesystem). Rebuild the index "
            "locally with `python -m pipeline.index`, commit data/processed/ and redeploy.",
        )
    _check_ingest_token(settings, x_ingest_token, authorization)
    if not _ingest_lock.acquire(blocking=False):
        return JSONResponse({"status": "busy", "detail": "an ingest is already running"}, status_code=409)
    try:
        if req.full and not settings.database_path.exists():
            raise HTTPException(
                409,
                f"full ETL needs the scraper database at {settings.database_path} (run the crawler first)",
            )
        if not (settings.processed_dir / "chunks.parquet").exists() and not req.full:
            raise HTTPException(409, "chunks.parquet not found - run the ETL (full=true) first")
        before = rss_mb()
        step = _run_child("pipeline.run" if req.full else "pipeline.index", settings)
        try:
            chunks = svc.retriever.reload()
        except IndexNotBuilt as exc:
            raise HTTPException(409, f"rebuilt index could not be loaded: {exc}") from exc
        release_memory()
        log.info(
            "ingest_finished", extra={**step, "chunks": chunks, "rss_before": before, "rss_after": rss_mb()}
        )
        return {
            "status": "rebuilt",
            "chunks": chunks,
            "index_version": getattr(svc.retriever, "meta", {}).get("dir"),
            "seconds": step["seconds"],
        }
    finally:
        _ingest_lock.release()
