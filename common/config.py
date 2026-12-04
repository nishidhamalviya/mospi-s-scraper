"""Central configuration. Every knob is an environment variable (or a line in .env)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ---------------------------------------------------------------- general
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    db_path: Optional[Path] = None  # defaults to <data_dir>/mospi.db

    # ---------------------------------------------------------------- scraper
    user_agent: str = "MoSPI-RAG-Research-Bot/1.0 (+mailto:you@example.com)"
    seed_urls: str = "https://www.mospi.gov.in/publications-reports"  # comma separated
    max_pages: int = 5  # listing pages per seed per run
    max_items_per_run: int = 100  # detail pages / items per run
    concurrency: int = 4  # worker threads for detail pages
    request_delay_seconds: float = 1.0  # min delay between requests to one host
    request_timeout_seconds: float = 30.0
    max_retries: int = 4
    backoff_base_seconds: float = 1.5
    respect_robots: bool = True
    use_playwright: bool = False  # render JS pages (pip install playwright)
    max_pdf_mb: int = 50
    max_files_per_run: int = 25
    max_tables_per_file: int = 5
    # Selector overrides (empty = heuristics). Handy if MoSPI changes its markup.
    item_selector: str = ""
    next_selector: str = ""
    detail_url_regex: str = (
        r"(publications?-reports?/innerpage|press[-_]?(release|note|brief)"
        r"|latest[-_]?release|/innerpage/)"
    )
    pagination_param: str = ""  # e.g. "page": synthesise ?page=N when no Next link exists

    # --------------------------------------------------------------- pipeline
    chunk_tokens: int = 400  # approx. tokens (whitespace words); see README
    chunk_overlap: int = 60
    min_chunk_tokens: int = 15
    strict_dates: bool = False  # True: drop docs with missing/invalid dates
    validate_urls_reachable: bool = False  # HEAD-check URLs (slow, polite)
    max_table_rows_in_chunk: int = 60

    # ------------------------------------------------------------ embeddings
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = 64

    # -------------------------------------------------------------------- rag
    llm_provider: str = "ollama"
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "openai/gpt-oss-20b"
    groq_timeout_seconds: float = 60.0
    # gpt-oss reasoning tokens count against this budget; Groq free tier is ~8K tokens/minute in total
    groq_max_completion_tokens: int = 1024
    groq_reasoning_effort: str = "low"  # only sent to gpt-oss models
    llm_max_retries: int = 2  # retries on 429/5xx/timeouts (never after streaming has started)
    llm_retry_max_wait_seconds: float = 10.0  # longer Retry-After -> return 429 to the caller instead
    llm_health_cache_seconds: float = 300.0  # /health never calls the LLM provider more often than this

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3:instruct"
    ollama_num_ctx: int = 4096
    ollama_timeout_seconds: float = 300.0
    ollama_num_predict: int = 384
    top_k: int = 5
    fetch_k: int = 20
    use_mmr: bool = True
    mmr_lambda: float = 0.6
    max_chunks_per_doc: int = 3
    min_score: float = 0.0
    temperature: float = 0.1
    max_context_chars: int = 9000
    api_url: str = "http://localhost:8000"

    # ----------------------------------------------------------------- ingest
    ingest_token: str = ""  # if set, POST /ingest requires header X-Ingest-Token (or Bearer) = this value
    ingest_timeout_seconds: float = 900.0
    # None = auto: disabled on Vercel (read-only filesystem, no ETL deps), enabled elsewhere (Render, local)
    ingest_enabled: Optional[bool] = None

    @property
    def ingest_allowed(self) -> bool:
        if self.ingest_enabled is not None:
            return self.ingest_enabled
        return not os.environ.get("VERCEL")

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_TOKENS")
        if self.groq_max_completion_tokens < 64:
            raise ValueError("GROQ_MAX_COMPLETION_TOKENS must be at least 64")
        return self

    # ------------------------------------------------------------- derived
    @property
    def seed_url_list(self) -> List[str]:
        return [u.strip() for u in self.seed_urls.split(",") if u.strip()]

    @property
    def database_path(self) -> Path:
        return self.db_path or self.data_dir / "mospi.db"

    @property
    def raw_pdf_dir(self) -> Path:
        return self.data_dir / "raw" / "pdf"

    @property
    def raw_html_dir(self) -> Path:
        return self.data_dir / "raw" / "html"

    @property
    def raw_text_dir(self) -> Path:
        return self.data_dir / "raw" / "text"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.processed_dir / "index"

    def ensure_dirs(self) -> None:
        for d in (
            self.raw_pdf_dir,
            self.raw_html_dir,
            self.raw_text_dir,
            self.processed_dir,
            self.index_dir,
            self.database_path.parent,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
