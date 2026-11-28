from pathlib import Path

from scraper.parsers import file_type, is_file_url, parse_detail, parse_listing

FIX = Path(__file__).parent / "fixtures"
BASE = "https://www.mospi.gov.in/publications-reports"
REGEX = r"(publications?-reports?/innerpage|press[-_]?(release|note|brief)|latest[-_]?release)"


def test_listing_items_titles_dates_and_next():
    page = parse_listing((FIX / "listing_page1.html").read_text(), BASE, detail_regex=REGEX)
    by_url = {i.url: i for i in page.items}
    assert set(by_url) == {
        "https://www.mospi.gov.in/publications-reports/innerpage/101",
        "https://www.mospi.gov.in/publications-reports/innerpage/102",
        "https://www.mospi.gov.in/files/flash_nov.pdf",
    }
    cpi = by_url["https://www.mospi.gov.in/publications-reports/innerpage/101"]
    assert cpi.title == "All India Consumer Price Index (CPI) for November 2025"
    assert cpi.date_raw == "2025-12-12"
    assert not cpi.is_file
    pdf = by_url["https://www.mospi.gov.in/files/flash_nov.pdf"]
    assert pdf.is_file
    assert pdf.title.startswith(
        "Flash Report on Infrastructure"
    )  # generic "Download" text replaced by row title
    assert page.next_url == "https://www.mospi.gov.in/publications-reports?page=2"


def test_last_page_has_no_next():
    page = parse_listing((FIX / "listing_page2.html").read_text(), BASE, detail_regex=REGEX)
    assert page.next_url is None
    assert len(page.items) == 2


def test_listing_with_css_selector_override():
    html = (
        '<div class="card"><h3>Card Title Here</h3><a href="/x/y.pdf">go</a><span>3 March 2025</span></div>'
    )
    page = parse_listing(html, BASE, item_selector="div.card")
    assert page.items[0].title == "Card Title Here"
    assert page.items[0].date_raw == "2025-03-03"


def test_detail_parse_full_record():
    d = parse_detail((FIX / "detail_101.html").read_text(), BASE + "/innerpage/101")
    assert d.title == "All India Consumer Price Index (CPI) for November 2025"
    assert d.date_published == "2025-12-12"
    assert "0.71 percent" in d.summary or "Provisional" in d.summary
    assert d.category_raw == "Press Release"
    assert d.file_links == [
        "https://www.mospi.gov.in/uploads/publications_reports/cpi_nov2025.pdf"
    ]  # deduped
    assert "Menu" not in d.body_text  # nav stripped


def test_detail_date_from_time_tag_and_title_suffix():
    d = parse_detail((FIX / "detail_102.html").read_text(), BASE + "/innerpage/102")
    assert d.date_published == "2025-11-28"
    assert d.file_links == []


def test_detail_date_from_label_text():
    d = parse_detail((FIX / "detail_103.html").read_text(), BASE + "/innerpage/103")
    assert d.date_published == "2025-11-15"


def test_detail_handles_garbage_html():
    d = parse_detail("<html><body>not much</body></html>", BASE)
    assert d.title == "" and d.file_links == []


def test_file_helpers():
    assert is_file_url("https://x/a/B.PDF?x=1") and not is_file_url("https://x/a")
    assert file_type("https://x/a/b.xlsx") == "xlsx" and file_type("https://x/a/b") == "html"
