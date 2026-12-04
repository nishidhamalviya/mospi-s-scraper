from pathlib import Path

from scraper.parse import clean_table, extract_pdf

PDF = Path(__file__).parent / "fixtures" / "sample.pdf"


def test_extract_text_and_table():
    out = extract_pdf(PDF)
    assert out.pages == 1
    assert "0.71 percent" in out.text
    assert out.tables, "expected at least one table"
    t = out.tables[0]
    assert t.rows[0] == ["Month", "CPI Combined", "Inflation (%)"]
    assert ["November 2025", "198.0", "0.71"] in t.rows
    assert (t.n_rows, t.n_cols) == (4, 3)


def test_max_tables_zero_still_returns_text():
    assert extract_pdf(PDF, max_tables=0).tables == []


def test_clean_table_drops_empty_rows_and_trims():
    assert clean_table([[" a ", None], [None, ""], ["b\n", "c"]]) == [["a", ""], ["b", "c"]]
