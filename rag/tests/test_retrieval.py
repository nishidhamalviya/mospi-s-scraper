import numpy as np
import pandas as pd

from common.config import Settings
from rag.embeddings import HashEmbedder
from rag.prompt import NOT_FOUND, SYSTEM_PROMPT, build_messages, format_citations, is_not_found
from rag.retriever import RetrievedChunk, Retriever, mmr
from rag.vectorstore import VectorIndex


def test_hash_embedder_is_deterministic_and_normalised():
    e = HashEmbedder()
    v = e.encode_documents(["consumer price index", "consumer price index"])
    assert np.allclose(v[0], v[1]) and abs(np.linalg.norm(v[0]) - 1) < 1e-5
    q = e.encode_query("consumer price")
    assert float(v[0] @ q) > float(v[0] @ e.encode_query("labour force survey"))


def test_vector_index_roundtrip_and_search(tmp_path):
    vecs = HashEmbedder().encode_documents(["alpha beta", "gamma delta", "epsilon zeta"])
    idx = VectorIndex.build(vecs)
    idx.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    ids, scores = loaded.search(HashEmbedder().encode_query("gamma delta"), 2)
    assert ids[0] == 1 and scores[0] > scores[1]
    # numpy fallback path agrees with faiss path
    ids2, _ = VectorIndex(vecs).search(HashEmbedder().encode_query("gamma delta"), 2)
    assert ids2[0] == 1


def test_mmr_prefers_diverse_results_and_caps_per_doc():
    vecs = np.array([[1, 0], [0.99, 0.14], [0, 1]], dtype="float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    rel = np.array([0.9, 0.89, 0.5])
    assert mmr(rel, vecs, 2, lam=1.0) == [0, 1]  # pure relevance
    assert mmr(rel, vecs, 2, lam=0.3) == [0, 2]  # diversity kicks in
    assert mmr(rel, vecs, 3, lam=1.0, doc_ids=["a", "a", "b"], max_per_doc=1) == [0, 2]


def _chunk(i, text="CPI rose 0.71 percent", doc="d1"):
    return RetrievedChunk(
        f"c{i}", doc, "CPI Nov 2025", "https://x.org/cpi", "2025-12-12", "press_release", "pdf", 2, text, 0.8
    )


def test_prompt_contains_required_instruction_and_context():
    msgs, used = build_messages("What is CPI?", [_chunk(1), _chunk(2, doc="d2")], 10_000)
    assert msgs[0]["content"].startswith("Answer strictly from the provided context.")
    assert "I don't have that in my data." in SYSTEM_PROMPT
    assert "https://x.org/cpi" in msgs[1]["content"] and "page 2" in msgs[1]["content"]
    assert len(used) == 2


def test_prompt_respects_context_budget():
    big = _chunk(1, text="word " * 1000)
    _, used = build_messages("q", [big, _chunk(2), _chunk(3)], 600)
    assert len(used) == 1  # first chunk always kept, rest dropped


def test_citations_deduped_per_document():
    cites = format_citations([_chunk(1), _chunk(2), _chunk(3, doc="d2")])
    assert [c["chunk_ids"] for c in cites] == [["c1", "c2"], ["c3"]]


def test_not_found_detection():
    assert is_not_found(NOT_FOUND) and is_not_found("I don\u2019t have that in my data.")
    assert not is_not_found("Inflation was 0.71 percent")


def test_retriever_end_to_end_on_tiny_index(tmp_path):
    s = Settings(_env_file=None, data_dir=tmp_path, embedding_backend="hash", top_k=2, fetch_k=5)
    texts = [
        "consumer price index inflation food",
        "industrial production manufacturing output",
        "labour force survey unemployment rate",
    ]
    chunks = pd.DataFrame(
        {
            "chunk_id": ["a", "b", "c"],
            "doc_id": ["d1", "d2", "d3"],
            "file_id": "",
            "source_type": "page",
            "chunk_index": 0,
            "page": 1,
            "text": texts,
            "n_tokens": 5,
            "title": ["CPI", "IIP", "PLFS"],
            "url": ["https://x/1", "https://x/2", "https://x/3"],
            "date_published": "2025-01-01",
            "category": "press_release",
            "subject": "general",
        }
    )
    s.ensure_dirs()
    chunks.to_parquet(s.processed_dir / "chunks.parquet", index=False)
    from pipeline.index import build_index

    meta = build_index(s)
    assert meta["n_chunks"] == 3
    r = Retriever(s)
    top = r.retrieve("what is the unemployment rate", k=1)
    assert top[0].title == "PLFS"
    # stale-index protection
    chunks.iloc[:2].to_parquet(s.processed_dir / "chunks.parquet", index=False)
    import pytest

    from rag.retriever import IndexNotBuilt

    with pytest.raises(IndexNotBuilt):
        Retriever(s).load()
