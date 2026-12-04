"""Pure normalisation helpers (dates, whitespace, categories, ids, hashes)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime, timezone
from typing import Iterable, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from dateutil import parser as dateparser

_WS = re.compile(r"\s+")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)
_ORDINAL = re.compile(r"(\d)(st|nd|rd|th)\b", re.I)
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC = re.compile(r"\b(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})\b")  # dd/mm/yyyy (India)
_DAY_MONTH_YEAR = re.compile(r"\b\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{4}\b")
_MONTH_DAY_YEAR = re.compile(r"\b[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}\b")
_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid"}


def clean_text(value: Optional[object]) -> str:
    """Collapse whitespace, strip zero-width chars and NBSP. Non-strings (e.g. an int year) are str()-ed."""
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = value.replace("\xa0", " ").translate(_ZERO_WIDTH)
    return _WS.sub(" ", value).strip()


def _valid(d: date) -> bool:
    return 1950 <= d.year <= date.today().year + 1


def parse_date(raw: Optional[object]) -> Optional[str]:
    """Find the first plausible date in `raw` and return it as ISO YYYY-MM-DD.

    Numeric dates are read day-first (Indian convention). ISO dates are parsed
    explicitly because dateutil's dayfirst flag would mangle them.
    """
    text = _ORDINAL.sub(r"\1", clean_text(raw))
    if not text:
        return None
    candidates = []
    for regex, kind in (
        (_ISO, "iso"),
        (_NUMERIC, "dmy"),
        (_DAY_MONTH_YEAR, "text"),
        (_MONTH_DAY_YEAR, "text"),
    ):
        for m in regex.finditer(text):
            candidates.append((m.start(), kind, m))
    for _, kind, m in sorted(candidates, key=lambda c: c[0]):
        try:
            if kind == "iso":
                d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            elif kind == "dmy":
                d = date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            else:
                d = dateparser.parse(m.group(0), dayfirst=True).date()
        except (ValueError, OverflowError):
            continue
        if _valid(d):
            return d.isoformat()
    return None


_CATEGORY_RULES = [
    ("release_calendar", ("release calendar", "advance release", "releasecalender")),
    (
        "press_release",
        (
            "press release",
            "press note",
            "press brief",
            "press-release",
            "press_release",
            "latestrelease",
            "latest_release",
            "latest-release",
        ),
    ),
    ("survey_report", ("survey", "plfs", "asuse", "hces", "nss")),
    ("publication", ("publication", "annual report", "handbook", "statistical year", "bulletin")),
    ("report", ("report",)),
    ("data_release", ("index", "cpi", "iip", "gdp", "estimates")),
]

_SUBJECT_RULES = [
    ("consumer_prices", ("consumer price", "cpi", "inflation", "hces", "consumption expenditure")),
    ("industry", ("industrial production", "iip", "annual survey of industries", "asi")),
    ("national_accounts", ("gdp", "national accounts", "gross value added", "gva", "nas ")),
    ("labour", ("plfs", "labour force", "employment", "unemployment", "payroll", "epf")),
    ("infrastructure_projects", ("infrastructure", "flash report", "project monitoring")),
    ("sdg_environment", ("sdg", "sustainable development", "envistats", "environment", "ocean")),
    ("agriculture", ("agricultur", "crop", "livestock", "fishing")),
    ("gender_social", ("women and men", "gender", "children in india", "social")),
    ("services_enterprises", ("asuse", "unincorporated", "services production", "isp")),
]


def standardize_category(raw: str = "", url: str = "", title: str = "") -> str:
    """Map messy labels/URLs/titles to a small controlled vocabulary."""
    for haystack in (raw.lower(), url.lower(), title.lower()):
        if not haystack:
            continue
        for label, needles in _CATEGORY_RULES:
            if any(n in haystack for n in needles):
                return label
    return "other"


def infer_subject(title: str, summary: str = "") -> str:
    text = f" {title} {summary} ".lower()
    for label, needles in _SUBJECT_RULES:
        if any(n in text for n in needles):
            return label
    return "general"


def canonical_url(url: str) -> str:
    p = urlparse(url.strip())
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if k not in _TRACKING_PARAMS))
    return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path, "", query, ""))


def short_id(*parts: str) -> str:
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def document_id(url: str) -> str:
    return short_id(canonical_url(url))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint(
    title: str, date_published: Optional[str], summary: str, file_links: Iterable[str], body_text: str = ""
) -> str:
    """Stable content hash of the *extracted record* (immune to CSRF tokens, timestamps, etc.)."""
    payload = json.dumps(
        [title, date_published, summary, sorted(file_links), body_text],
        ensure_ascii=False,
    )
    return sha256_bytes(payload.encode("utf-8"))


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None).isoformat() + "Z"
