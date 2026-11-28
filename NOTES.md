# Submission note: what worked, what didn't, what's next

**Worked (verified by tests in a sandbox):** the complete flow on a mocked site — pagination, detail pages, PDF text + table
extraction, idempotent re-runs (second crawl = 0 new / all unchanged; 304 handling), validation, Parquet, chunk lineage,
catalog.json, FAISS index, MMR retrieval, FastAPI endpoints (including streaming), 57 passing tests, black/isort/mypy clean.

**Not verified yet (fill in after you run it on your machine):**
* Live MoSPI markup — tune `SEED_URLS`, `ITEM_SELECTOR`, `NEXT_SELECTOR`, `DETAIL_URL_REGEX` (or `USE_PLAYWRIGHT`) and record what you changed.
* `docker compose up` with real Ollama/Llama 3 and the real bge-small model (the sandbox had no Docker, GPU, or model downloads).
  Embedding/answer quality has been exercised only with a deterministic hash embedder and a stub LLM.
* Answer quality: try 10–15 real questions and note failures (good material for the "what didn't work" paragraph).

**Next:** hybrid retrieval + reranking, English-preferred filtering, OCR fallback, small Q&A eval set, scheduled DAG.
