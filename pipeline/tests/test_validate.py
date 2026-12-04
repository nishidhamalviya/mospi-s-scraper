import pandas as pd

from pipeline.validate import valid_iso_date, validate_documents


def frame(rows):
    base = {"created_at": "2025-01-01", "hash": None, "date_published": "2025-01-01"}
    return pd.DataFrame([{**base, "hash": f"h{i}", **r} for i, r in enumerate(rows)])


def test_validation_rules():
    df = frame(
        [
            {"id": "1", "title": "Good one", "url": "https://x.org/1"},
            {"id": "2", "title": "", "url": "https://x.org/2"},
            {"id": "3", "title": "Bad url", "url": "ftp://nope"},
            {"id": "4", "title": "Dup url", "url": "https://x.org/1"},
            {"id": "5", "title": "Good one", "url": "https://x.org/5"},  # same title+date
            {"id": "6", "title": "No date", "url": "https://x.org/6", "date_published": None},
        ]
    )
    clean, report = validate_documents(df)
    assert list(clean["id"]) == ["1", "6"]
    assert report["dropped"] == {
        "empty_title": 1,
        "invalid_url": 1,
        "duplicate_url": 1,
        "duplicate_title_and_date": 1,
    }
    assert report["warnings"] == {"missing_or_invalid_date": 1}
    assert list(clean["date_valid"]) == [True, False]


def test_strict_dates_and_url_checker():
    df = frame(
        [
            {"id": "1", "title": "No date", "url": "https://x.org/1", "date_published": None},
            {"id": "2", "title": "Dead link", "url": "https://x.org/2"},
        ]
    )
    clean, report = validate_documents(df, strict_dates=True, url_checker=lambda u: False)
    assert clean.empty and report["dropped"] == {"invalid_date": 1, "unreachable_url": 1}


def test_valid_iso_date():
    assert valid_iso_date("2025-02-03") and not valid_iso_date("2025-13-01") and not valid_iso_date(None)
    assert not valid_iso_date("1900-01-01")
