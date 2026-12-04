# MoSPI Scraper + Llama-3 RAG Q&A

An incremental scraper for the Ministry of Statistics and Programme Implementation (MoSPI) website,
an ETL/data-quality pipeline, and a retrieval-augmented chatbot that answers **only** from the scraped corpus
and cites its sources. Local LLM via Ollama (Llama 3 Instruct), embeddings via sentence-transformers, FAISS index.

```
 seed URLs ──► scraper.crawl ──► SQLite (documents, files, tables)      data/mospi.db
                 │  listing pages + pagination, detail pages, ETag/304, content fingerprints
                 ▼
              scraper.parse ──► data/raw/pdf/…  + extracted text + tables (pdfplumber)
                 ▼
              pipeline.run  ──► validate ─► Parquet ─► chunks (doc→chunk lineage) ─► catalog.json
                 │                                              └─► embeddings ─► FAISS index
                 ▼                                                      data/processed/…
              rag.api (FastAPI) ◄── retrieve (top-k / MMR) ──┘   POST /ask · /ask/stream · /ingest · GET /health
                 ▲
              rag.ui (Streamlit): streaming answer, clickable sources + snippets, k / temperature controls
```

## Quick start

### Docker (matches the assignment's `docker compose up`)
```bash
cp .env.example .env              # set USER_AGENT to something with your contact details
docker compose up --build         # ollama + model pull (~4.7 GB, first run only) + api + ui
# in another terminal, build the corpus on demand:
make docker-crawl                 # = docker compose --profile tools run --rm scraper python -m scraper.crawl
make docker-parse
make docker-etl                   # chunk + embed + index -> data/processed
curl -X POST localhost:8000/ingest   # (or click "Rebuild index" in the UI) to hot-reload the index
```
UI:  · API docs: 
(website vercel)
### Local
```bash
make install && source .venv/bin/activate
make crawl parse etl              # or: make demo ; then report with: make report
ollama pull llama3:instruct       # needs Ollama running locally
make serve-api                    # terminal 1
make serve-ui                     # terminal 2
```

| Command | What it does |
|---|---|
| `make crawl` / `python -m scraper.crawl --seed-url URL --max-pages 5` | discover + fetch listing/detail pages (idempotent) |
| `make parse` / `python -m scraper.parse [--refresh] [--retry-errors]` | download PDFs, extract text + tables |
| `make report` / `python -m scraper.report [--json]` | run summary |
| `make etl` / `python -m pipeline.run [--no-index]` | validate → Parquet → chunks → catalog → vector index |
| `make index` | rebuild only the vector index |
| `make test` · `make lint` · `make typecheck` | pytest · black+isort · mypy |

## Production deployment (Render, 512 MB)

* **Python 3.12** everywhere: `.python-version`, `pyproject.toml` (`requires-python`), `uv.lock`, Dockerfiles.
  Vercel only supports 3.12-3.14, and all pinned wheels exist for 3.12. Dependencies are declared twice on
  purpose and kept identical by `tests/test_packaging.py`: `pyproject.toml` + `uv.lock` (Vercel; API runtime
  only, ETL in the `etl` extra) and `requirements.txt` (Render; API + ETL so `/ingest` works).
* **Build command:** `pip install -r requirements.txt && python -m pipeline.index --ensure`
  **Start command:** `uvicorn rag.api:app --host 0.0.0.0 --port $PORT --workers 1` - one worker; every worker
  is a separate process with its own copy of the index. **Health check path:** `/health`.
* **Env vars:** `LLM_PROVIDER=groq`, `GROQ_API_KEY` (secret), `GROQ_MODEL=openai/gpt-oss-20b`, `INGEST_TOKEN`
  (required header `X-Ingest-Token` for `POST /ingest`), `MALLOC_ARENA_MAX=2`. `render.yaml` has the same.
* **Memory (measured on the 19,674-chunk corpus):** ~135 MB RSS serving; ~390 MB peak while `/ingest`
  rebuilds (the rebuild runs in a child process, so the API's memory is unchanged afterwards).
* **Index layout:** `data/processed/index/meta.json` points at a versioned `bm25-*/` directory holding the
  BM25 postings (NumPy), the vocabulary and `chunks.sqlite` (chunk text + citation metadata). Rebuild with
  `python -m pipeline.index` after changing `chunks.parquet`, and commit `data/processed/`.
* **Status codes:** `/ask` returns 503 (index or LLM not configured), 429 + `Retry-After` (Groq rate limit -
  free tier is ~8K tokens/min), 504 (LLM timeout) and 502 only for real upstream LLM errors, always with a JSON
  `detail`. A 502 *without* a JSON body comes from Render's proxy (instance down/restarting), not this app.

### Vercel (serverless)

* Entrypoint `main.py` (`app`), declared in `pyproject.toml` `[tool.vercel] entrypoint = "main:app"`;
  `vercel.json` sets `maxDuration` and keeps legacy index files, tests and raw data out of the bundle
  (~170 MB of the 500 MB limit). Vercel installs from `uv.lock` - regenerate it with `uv lock` after
  changing dependencies.
* Env vars: `LLM_PROVIDER=groq`, `GROQ_API_KEY`, `GROQ_MODEL`. `POST /ingest` returns 501 on Vercel
  (read-only filesystem): rebuild the index locally, commit `data/processed/`, redeploy.

## Repository layout
```
scraper/    models, http (polite client), parsers (listing/detail), normalize, db, crawl, parse, report
pipeline/   validate, chunk, catalog, index, run
rag/        embeddings, vectorstore, retriever (top-k + MMR), prompt, llm (Ollama), service, api, ui/
common/     pydantic-settings config + JSON logging
infra/      Dockerfile.scraper / .api / .ui          docker-compose.yml, Makefile, .env.example at root
data/       raw/ (html, pdf, text)  processed/ (parquet, catalog, index)
```

## Assignment requirement → where it lives
| Requirement | Implementation |
|---|---|
| Discovery, pagination | `scraper/crawl.py::discover` — follows `rel=next` / "Next" links, optional `PAGINATION_PARAM`, loop protection |
| Incremental fetch | `documents.hash` = sha256 of the *extracted record*; `http_cache` keeps ETag/Last-Modified → conditional GET → 304; `files.file_hash` = sha256 of PDF bytes |
| Metadata model | `Document(id,title,url,date_published,category,subject,summary,file_links[])` |
| PDF text + table | `scraper/parse.py::extract_pdf` (pdfplumber): per-page text + up to `MAX_TABLES_PER_FILE` tables → `tables` rows (JSON) |
| Normalisation | `scraper/normalize.py`: day-first dates → ISO, whitespace/NBSP/zero-width cleanup, category + subject vocabularies |
| Politeness | robots.txt (+ crawl-delay), descriptive User-Agent, per-host rate limit, exponential backoff + `Retry-After`, size caps |
| Config | everything via env / `.env` (`common/config.py`, see `.env.example`) |
| Structured logs | JSON lines; errors carry `url`, `status`, `reason` |
| Storage | SQLite with `documents`, `files`, `tables` (+ `http_cache`, `runs`) exactly as specified, plus Parquet in `data/processed` |
| ETL, validation, catalog | `pipeline/` — validator (title, date, URL, dedupe by URL/hash/title+date, optional reachability), `datasets/catalog.json` with counts by category/subject/year/month + file manifest (bytes, sha256, rows) |
| Orchestration | `make etl` / `python -m pipeline.run` (single command, reproducible) |
| RAG | Ollama Llama 3 Instruct · bge-small-en-v1.5 · FAISS · top-k or MMR (`TOP_K`, `FETCH_K`, `MMR_LAMBDA`) |
| Prompt | system prompt starts with the mandated instruction; refuses with *"I don't have that in my data."* |
| API | `POST /ask`, `POST /ask/stream` (NDJSON), `POST /ingest`, `GET /health` |
| UI | Streamlit: streaming, source links + snippets, sliders for k and temperature, "Rebuild index" |
| Tests | 57 tests: unit (HTML parsers, PDF parser, normalizers, HTTP client, DB, chunker, validator, MMR, prompt, API) + `tests/integration/test_end_to_end.py` (mock site + sample PDF → crawl → parse → ETL → index → retrieval) |

## Design decisions and trade-offs
* **Fingerprint = hash of the extracted record, not raw bytes.** Raw HTML often changes on every request (CSRF tokens, timestamps),
  which would defeat incremental fetching. Raw bytes are still saved to `data/raw/html` and PDFs are hashed by bytes.
* **Chunk size 400 "tokens" (whitespace words), 60 overlap** instead of 800–1200. bge-small truncates at 512 word-pieces, so 1000-token
  chunks would be silently cut before embedding. Set `CHUNK_TOKENS=1000` if you switch to a long-context embedder (e.g. bge-m3).
* **Tables are indexed as text chunks** (`source_type=table`) so numeric questions ("what was CPI in Oct 2025?") are answerable;
  the structured JSON is also kept in the `tables` table.
* **Citations are built server-side** from the retrieved chunks, not trusted from the LLM; the LLM is also asked to list sources.
  If it answers "I don't have that in my data." the citation list is cleared.
* **Stale-index guard:** `index/meta.json` stores the sha256 of `chunks.parquet`; the retriever refuses to serve a mismatched index.
* **Custom validator instead of Great Expectations**: fewer dependencies, explicit rules, JSON report in `validation_report.json`.
* **FAISS flat index** (exact search) — fine up to ~10⁵–10⁶ chunks; NumPy fallback if FAISS is unavailable.

## Known limits (please read)
* **Live-site selectors are unverified.** The sandbox this repo was built in could not load `mospi.gov.in`. From public search results the
  current site uses URLs such as `/publications-reports/innerpage/<id>` and files under `/uploads/...`, and may render its listings with
  JavaScript. The scraper therefore (a) uses link heuristics + `DETAIL_URL_REGEX` by default, (b) lets you override with `ITEM_SELECTOR` /
  `NEXT_SELECTOR` / `PAGINATION_PARAM`, and (c) supports `USE_PLAYWRIGHT=true` for JS-rendered pages. **First step on your machine:** open the
  seed URL in a browser, inspect the markup, run `make crawl`, check `make report`, and tune those variables. A `no_items_on_listing_page` log
  line means the selectors need adjusting. Tests use mock pages that mimic the expected structure.
* PDFs without a text layer (scans) are stored but yield no text — OCR is not implemented (a warning is logged).
* Only PDFs are downloaded/parsed; XLS/CSV links are recorded in `files` with status `skipped`.
* Multi-column PDFs and tables without ruling lines can be extracted imperfectly by pdfplumber.
* Llama 3 8B on CPU is slow (tens of seconds per answer); streaming keeps the UI responsive.
* Hindi/English twin releases are both indexed; retrieval does not yet prefer English.

## Future improvements
Embedding cache; doc-ID-aware reranking / cross-encoder; hybrid BM25 + dense retrieval; metadata filters (date/category) in the UI; OCR
fallback; XLSX ingestion; Prefect/Airflow DAG with backfills; Great Expectations data docs; Q&A eval set with accuracy metrics; Grafana
dashboard over the `runs` table.
