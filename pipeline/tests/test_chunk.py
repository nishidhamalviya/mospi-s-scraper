import pytest

from pipeline.chunk import chunk_pages, estimate_tokens, table_to_text


def test_chunks_respect_size_overlap_and_cover_everything():
    text = " ".join(f"w{i}." if i % 10 == 9 else f"w{i}" for i in range(1000))
    chunks = chunk_pages([text], size=100, overlap=20)
    assert len(chunks) > 8
    assert all(estimate_tokens(c) <= 100 for c, _ in chunks)
    first, second = chunks[0][0].split(), chunks[1][0].split()
    assert set(first[-20:]) & set(second[:25])  # overlap present
    assert set(" ".join(c for c, _ in chunks).split()) == set(text.split())  # nothing lost


def test_page_numbers_follow_first_word():
    pages = ["alpha beta gamma. " * 30, "delta epsilon zeta. " * 30]
    chunks = chunk_pages(pages, size=50, overlap=5)
    assert chunks[0][1] == 1 and chunks[-1][1] == 2


def test_empty_and_invalid():
    assert chunk_pages([""], 100, 10) == []
    with pytest.raises(ValueError):
        chunk_pages(["a b c"], 10, 10)


def test_table_to_text_truncates():
    rows = [["a", "b"]] * 5
    out = table_to_text(rows, 2)
    assert out.splitlines()[0] == "a | b" and "3 more rows" in out
