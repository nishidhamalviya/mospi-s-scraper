# Production fixes (2026-12-04)

Root cause of the Render failures: the BM25 loader re-tokenised `bm25.json` into one Python `Counter` per
chunk, taking the API to ~1,000 MB RSS at startup; under a 512 MB limit it is OOM-killed (reproduced: exit 137).

## Memory
- `rag/bm25.py`: same tokenizer + identical BM25 formula, stored as flat NumPy postings. Verified identical
  top-20 rankings vs. the old index on 200 queries over all 19,674 chunks (score diff <= 1.2e-7).
- `rag/chunkstore.py` (new): chunk text/metadata in a read-only SQLite file; the API no longer imports
  pandas/pyarrow. API RSS: ~1,000 MB -> ~135 MB. Load 2.3 s -> 0.1 s. Query ~70 ms -> 1-2 ms.
- `pipeline/index.py`: streaming build into a versioned directory + atomic `meta.json` swap; `--ensure` flag.
- `/ingest` rebuilds in a child process (peak ~390 MB total, API memory unchanged afterwards).
- `scraper/parse.py`: `page.close()` per page - 250-page PDF extraction 812 MB -> 58 MB peak, same text.
- `pipeline/catalog.py`: row counts from Parquet metadata, streamed hashes (no full-file reads).
- Removed stale `index.faiss` / `vectors.npy` / `bm25.json`; FAISS/torch moved to `requirements-vector.txt`.

## Retrieval / citations
- `k` is now honoured when the per-document cap filters the first `fetch_k` candidates.
- Citations include `pages`; table chunks show their page in the prompt.
- A failed reload keeps the previous index serving; legacy/stale/missing index -> clear 503.

## Groq / LLM (`rag/llm.py`)
- Missing `GROQ_API_KEY` no longer crashes every endpoint (was a 500 on `/health` too); key is whitespace-stripped.
- `reasoning_effort`/`include_reasoning` sent only to gpt-oss models (other models reject them).
- Upstream error bodies surfaced; 429 -> retry (short Retry-After) or HTTP 429; timeouts -> 504; auth -> 502.
- Stream parser tolerates empty `choices`, `null` content, in-stream `error` events; empty answers are errors.
- `/health` uses a cached LLM probe (no Groq call per health check).

## API (`rag/api.py`)
- `/health` always 200 with `status: ok|degraded`, index version/error, RSS. New `GET /`.
- `/ask/stream`: missing index is a real 503; mid-stream errors arrive as `error` events.
- `/ingest`: optional `INGEST_TOKEN`, single-flight lock (409 when busy), 409 for `full=true` without the
  scraper DB (was a 500 and created an empty `mospi.db`).

## Scraper / ETL
- Numeric `published_year` from the MoSPI API crashed `parse_date`; fixed. API titles whitespace-normalised
  (existing docs will show as `updated` once on the next crawl). API discovery de-duplicates URLs and stops
  when a page repeats. One failing item no longer aborts a crawl run.
- `pipeline.run` errors clearly when `mospi.db` is missing; writes Parquet with 2,000-row groups.

## Deployment
- `.python-version` = 3.11 (Render's default is now 3.14; pinned numpy 1.26.4/pyarrow 17 have no wheels).
- `requirements.txt` is the lean production set; `render.yaml` blueprint; Dockerfile binds `$PORT`, one worker,
  checks/rebuilds the index at build time; `.gitignore` no longer ignores `data/processed/`.
