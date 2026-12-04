PY ?= python
COMPOSE ?= docker compose

.PHONY: install crawl parse report etl index up down test lint fmt typecheck demo \
        docker-crawl docker-parse docker-etl serve-api serve-ui

install:            ## create venv + install everything
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt

# ------------------------------------------------------------- local pipeline
crawl:              ## crawl listing + detail pages (idempotent)
	$(PY) -m scraper.crawl
parse:              ## download PDFs, extract text + tables
	$(PY) -m scraper.parse
report:             ## run summary
	$(PY) -m scraper.report
etl:                ## validate -> parquet -> chunks -> catalog -> BM25 index
	$(PY) -m pipeline.run
index:              ## (re)build only the BM25 index from data/processed/chunks.parquet
	$(PY) -m pipeline.index
demo: crawl parse etl report

serve-api:
	uvicorn rag.api:app --host 0.0.0.0 --port 8000 --workers 1
serve-ui:
	API_URL=http://localhost:8000 streamlit run rag/ui/app.py

# ------------------------------------------------------------------- docker
up:                 ## ollama + model pull + api + ui
	$(COMPOSE) up --build
down:
	$(COMPOSE) down
docker-crawl:
	$(COMPOSE) --profile tools run --rm scraper python -m scraper.crawl
docker-parse:
	$(COMPOSE) --profile tools run --rm scraper python -m scraper.parse
docker-etl:
	$(COMPOSE) --profile tools run --rm pipeline

# ------------------------------------------------------------------ quality
test:
	$(PY) -m pytest -q
lint:
	black --check . && isort --check-only .
fmt:
	black . && isort .
typecheck:
	mypy common scraper pipeline rag
