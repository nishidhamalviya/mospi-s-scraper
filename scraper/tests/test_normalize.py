import pytest

from scraper.normalize import (
    canonical_url,
    clean_text,
    document_id,
    fingerprint,
    infer_subject,
    parse_date,
    standardize_category,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("12th December 2025", "2025-12-12"),
        ("Dated: 30 December 2024", "2024-12-30"),
        ("2025-03-19", "2025-03-19"),
        ("25/11/2025", "2025-11-25"),  # day-first
        ("Dec 30, 2024", "2024-12-30"),
        ("Released on 5th June, 2026", "2026-06-05"),
        ("no date here", None),
        ("", None),
        (None, None),
        ("31/02/2025", None),  # impossible date
        ("1st January 1850", None),  # implausible year
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def test_clean_text():
    assert clean_text("  a\xa0\xa0b \n c\u200b ") == "a b c"
    assert clean_text(None) == ""


def test_standardize_category():
    assert standardize_category("Press Release") == "press_release"
    assert standardize_category("", "https://x/uploads/latestReleases/a.pdf") == "press_release"
    assert standardize_category("", "", "Advance Release Calendar 2026-27") == "release_calendar"
    assert standardize_category("???") == "other"


def test_infer_subject():
    assert infer_subject("All India Consumer Price Index (CPI)") == "consumer_prices"
    assert infer_subject("Index of Industrial Production") == "industry"
    assert infer_subject("Something unrelated") == "general"


def test_canonical_url_and_ids_are_stable():
    a = canonical_url("HTTPS://WWW.MoSPI.gov.in/a/b?utm_source=x&id=2#frag")
    assert a == "https://www.mospi.gov.in/a/b?id=2"
    assert document_id("https://x.org/a") == document_id("https://x.org/a#top")


def test_fingerprint_changes_with_content_and_ignores_link_order():
    f1 = fingerprint("T", "2025-01-01", "s", ["b", "a"])
    assert f1 == fingerprint("T", "2025-01-01", "s", ["a", "b"])
    assert f1 != fingerprint("T2", "2025-01-01", "s", ["a", "b"])
