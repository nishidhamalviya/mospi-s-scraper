"""The compact BM25 index must rank exactly like the original (v1) implementation."""

import json
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from common.config import Settings
from rag.bm25 import BM25Index, tokenize
from rag.prompt import format_citations
from rag.retriever import IndexNotBuilt, Retriever


def reference_search(docs, query, k, k1=1.5, b=0.75):
    """Verbatim scoring logic of the original rag/bm25.py (v1)."""
    toks = [tokenize(d) for d in docs]
    lengths = [len(t) for t in toks]
    avg = sum(lengths) / max(len(lengths), 1)
    tfs = [Counter(t) for t in toks]
    dfs = Counter()
    for f in tfs:
        dfs.update(f.keys())
    n = len(docs)
    scores = []
    for i, f in enumerate(tfs):
        s = 0.0
        for term in tokenize(query):
            tf = f.get(term, 0)
            if not tf:
                continue
            df = dfs[term]
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / max(avg, 1)))
        scores.append(s)
    top = sorted(range(n), key=lambda i: scores[i], reverse=True)
    top = [i for i in top[:k] if scores[i] > 0]
    return top, [scores[i] for i in top]


DOCS = [
    "CPI inflation rose to 0.71 percent in November 2025",
    "Index of Industrial Production IIP grew 4 percent",
    "Periodic Labour Force Survey unemployment rate 5.2 percent",
    "unemployment unemployment rate among youth",
    "GDP growth estimate for Q2 2026",
    "",
    "CPI CPI CPI combined index food inflation",
]


@pytest.mark.parametrize(
    "query", ["unemployment rate", "CPI inflation", "rate rate", "percent", "nothing-matches-xyz", "the"]
)
def test_scores_and_order_match_reference(query, tmp_path):
    idx = BM25Index.build(DOCS)
    idx.save(tmp_path)
    loaded = BM25Index.load(tmp_path)
    for index in (idx, loaded):
        ids, scores = index.search(query, 5)
        ref_ids, ref_scores = reference_search(DOCS, query, 5)
        assert list(ids) == ref_ids
        assert np.allclose(scores, ref_scores, rtol=1e-6)


def test_ties_break_by_row_order_and_empty_inputs():
    idx = BM25Index.build(["same words here", "same words here", "other"])
    ids, _ = idx.search("same", 5)
    assert list(ids) == [0, 1]
    assert idx.search("same", 0)[0].size == 0
    empty = BM25Index.build([])
    assert empty.n == 0 and empty.search("x", 3)[0].size == 0


def test_backwards_compatible_constructor():
    assert BM25Index(DOCS).n == len(DOCS)


def _frame(n_big=6):
    """One long document that dominates the query, plus two small ones."""
    rows = []
    for i in range(n_big):
        rows.append(
            ("big", f"unemployment rate table {i} unemployment rate", "PLFS Annual", "https://x/big", i + 1)
        )
    rows.append(("d2", "unemployment rate for youth", "PLFS Monthly", "https://x/d2", 3))
    rows.append(("d3", "unemployment estimates by state", "State Report", "https://x/d3", 7))
    rows.append(("d4", "industrial production index", "IIP", "https://x/d4", 1))
    return pd.DataFrame(
        {
            "chunk_id": [f"c{i}" for i in range(len(rows))],
            "doc_id": [r[0] for r in rows],
            "file_id": "",
            "source_type": "pdf",
            "chunk_index": 0,
            "page": [r[4] for r in rows],
            "text": [r[1] for r in rows],
            "n_tokens": 5,
            "title": [r[2] for r in rows],
            "url": [r[3] for r in rows],
            "date_published": [None] + ["2025-01-01"] * (len(rows) - 1),
            "category": "press_release",
            "subject": "labour",
        }
    )


@pytest.fixture()
def built(tmp_path):
    from pipeline.index import build_index

    s = Settings(_env_file=None, data_dir=tmp_path, top_k=5, fetch_k=2, max_chunks_per_doc=2)
    s.ensure_dirs()
    _frame().to_parquet(s.processed_dir / "chunks.parquet", index=False)
    return s, build_index(s)


def test_per_document_cap_still_returns_k_results(built):
    s, _ = built
    hits = Retriever(s).retrieve("unemployment rate", k=4)
    docs = [h.doc_id for h in hits]
    assert docs.count("big") == 2  # capped
    assert set(docs) == {"big", "d2", "d3"}  # pool was widened beyond fetch_k=2 to fill k
    assert len(hits) == 4
    assert hits[0].page is not None and hits[0].url.startswith("https://x/")
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_null_date_and_citation_pages(built):
    s, _ = built
    hits = Retriever(s).retrieve("unemployment rate table", k=3)
    big = [h for h in hits if h.doc_id == "big"]
    assert big and big[0].date_published is None
    cites = format_citations(hits)
    assert cites[0]["pages"] and all(isinstance(p, int) for p in cites[0]["pages"])


def test_rebuild_keeps_previous_version_and_prunes_older(built):
    from pipeline.index import build_index

    s, first = built
    second = build_index(s)
    third = build_index(s)
    dirs = sorted(p.name for p in s.index_dir.iterdir() if p.is_dir())
    assert third["dir"] in dirs and second["dir"] in dirs and first["dir"] not in dirs
    assert Retriever(s).retrieve("industrial production", k=1)[0].doc_id == "d4"


def test_legacy_and_missing_index_are_reported(built, tmp_path):
    s, meta = built
    legacy = {k: v for k, v in meta.items() if k not in ("format", "dir")}
    (s.index_dir / "meta.json").write_text(json.dumps(legacy))
    with pytest.raises(IndexNotBuilt, match="Legacy"):
        Retriever(s).load()
    empty = Settings(_env_file=None, data_dir=tmp_path / "nothing")
    with pytest.raises(IndexNotBuilt, match="not found"):
        Retriever(empty).load()


def test_index_loads_without_chunks_parquet(built):
    s, _ = built
    (s.processed_dir / "chunks.parquet").unlink()
    r = Retriever(s)
    r.load()
    assert r.size == len(_frame())


def test_failed_reload_keeps_serving_old_index(built):
    s, _ = built
    r = Retriever(s)
    r.load()
    (s.index_dir / "meta.json").write_text("{}")
    with pytest.raises(IndexNotBuilt):
        r.reload()
    assert r.loaded and r.retrieve("industrial production", k=1)[0].doc_id == "d4"
    assert r.last_error
