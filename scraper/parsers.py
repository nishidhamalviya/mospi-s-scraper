"""HTML parsers for listing pages and detail pages (pure functions, easy to unit-test)."""

from __future__ import annotations

import re
from typing import Any, List, Optional
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup, Tag

from common.config import Settings
from scraper.models import ListingItem, ListingPage, ParsedDetail
from scraper.normalize import clean_text, parse_date

FILE_EXTS = (".pdf", ".xls", ".xlsx", ".csv", ".doc", ".docx", ".zip", ".ppt", ".pptx")
_SKIP_PREFIXES = ("mailto:", "javascript:", "tel:", "#")
_GENERIC_TEXT = {
    "view",
    "download",
    "read more",
    "more",
    "pdf",
    "click here",
    "details",
    "english",
    "hindi",
    "view pdf",
    "download pdf",
    "view more",
}
_NEXT_LABELS = {"next", "next »", "next ›", "»", "›", ">", "next page", "»»", "››"}
_SITE_SUFFIX = re.compile(r"\s*[|\-–—]\s*(MoSPI|Ministry of Statistics.*|Government of India.*)$", re.I)
_PUBLISHED_LABEL = re.compile(
    r"(?:published(?: on)?|release date|date of release|released on|dated?)\s*[:\-]?\s*(.{0,40})",
    re.I,
)


def is_file_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(FILE_EXTS)


def file_type(url: str) -> str:
    path = urlparse(url).path.lower()
    return path.rsplit(".", 1)[-1] if "." in path.rsplit("/", 1)[-1] else "html"


def _abs(base: str, href: Any) -> Optional[str]:
    if not href:
        return None
    href = str(href).strip()
    if not href or href.lower().startswith(_SKIP_PREFIXES):
        return None
    return urldefrag(urljoin(base, href))[0]


def _host(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def _row(a: Tag) -> Tag:
    for parent in a.parents:
        if parent.name in ("tr", "li", "article"):
            return parent
        if parent.name in ("body", "html", "table", "ul", "ol", "main", "tbody"):
            break
    return a.parent if isinstance(a.parent, Tag) else a


def _best_row_title(row: Tag) -> str:
    best = ""
    for el in row.find_all(["td", "h1", "h2", "h3", "h4", "h5", "p", "span", "div"]):
        text = clean_text(el.get_text(" "))
        looks_like_date = parse_date(text) is not None and len(text) < 25
        if len(text) < 8 or text.lower() in _GENERIC_TEXT or looks_like_date:
            continue
        if len(text) > len(best) and len(text) < 300:
            best = text
    return best


def _link_title(a: Tag) -> str:
    text = clean_text(a.get_text(" "))
    if len(text) < 4 or text.lower() in _GENERIC_TEXT:
        text = clean_text(str(a.get("title") or ""))
    if len(text) < 4 or text.lower() in _GENERIC_TEXT:
        text = _best_row_title(_row(a))
    return text


def _row_date(a: Tag) -> Optional[str]:
    row = _row(a)
    text = clean_text(row.get_text(" "))
    if row.name not in ("tr", "li", "article"):
        text = text[:300]  # fallback container may hold many entries
    return parse_date(text)


def _find_next(soup: BeautifulSoup, base_url: str, selector: str) -> Optional[str]:
    el: Optional[Tag] = None
    if selector:
        el = soup.select_one(selector)
    else:
        el = soup.select_one('a[rel~="next"], link[rel~="next"]')
        if el is None:
            for a in soup.find_all("a", href=True):
                label = clean_text(a.get_text(" ")).lower()
                aria = str(a.get("aria-label") or "").lower()
                if label in _NEXT_LABELS or aria in {"next", "next page"}:
                    el = a
                    break
    if el is None:
        return None
    classes = (
        " ".join(el.get("class") or [])
        + " "
        + " ".join((el.parent.get("class") or []) if isinstance(el.parent, Tag) else [])
    )
    if "disabled" in classes.lower():
        return None
    return _abs(base_url, el.get("href"))


def parse_listing(
    html: str,
    base_url: str,
    item_selector: str = "",
    next_selector: str = "",
    detail_regex: str = "",
) -> ListingPage:
    """Extract (url, title, date) items + next-page URL from a listing/index page."""
    soup = BeautifulSoup(html, "lxml")
    base_path = urlparse(base_url).path.rstrip("/")
    detail_re = re.compile(detail_regex, re.I) if detail_regex else None
    items: dict[str, ListingItem] = {}

    def add(url: Optional[str], title: str, date_raw: Optional[str]) -> None:
        if not url or url in items or url.rstrip("/") == base_url.rstrip("/"):
            return
        items[url] = ListingItem(
            url=url, title=title or url.rsplit("/", 1)[-1], date_raw=date_raw, is_file=is_file_url(url)
        )

    if item_selector:
        for node in soup.select(item_selector):
            a = node if node.name == "a" else node.find("a", href=True)
            if not isinstance(a, Tag):
                continue
            heading = node.find(["h1", "h2", "h3", "h4", "h5"])
            title = clean_text(heading.get_text(" ")) if heading else _link_title(a)
            add(_abs(base_url, a.get("href")), title, parse_date(node.get_text(" ")))
    else:
        for a in soup.find_all("a", href=True):
            url = _abs(base_url, a.get("href"))
            if not url:
                continue
            path = urlparse(url).path
            same_site = _host(url) == _host(base_url)
            is_detail = bool(
                detail_re and detail_re.search(path) and same_site and path.rstrip("/") != base_path
            )
            if is_detail or is_file_url(url):
                add(url, _link_title(a), _row_date(a))

    return ListingPage(items=list(items.values()), next_url=_find_next(soup, base_url, next_selector))


# ------------------------------------------------------------------ detail page
def _meta(soup: BeautifulSoup, *names: str) -> str:
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if isinstance(tag, Tag) and tag.get("content"):
            return clean_text(str(tag["content"]))
    return ""


def _main(soup: BeautifulSoup) -> Tag:
    for sel in ("main", "article", "[role=main]", "#content", "#main-content", ".content", "body"):
        found = soup.select_one(sel)
        if found:
            return found
    return soup  # type: ignore[return-value]


def _block_text(node: Tag) -> str:
    lines = [clean_text(line) for line in node.get_text("\n").splitlines()]
    out: List[str] = []
    for line in lines:
        if line and (not out or line != out[-1]):
            out.append(line)
    return "\n".join(out)


def parse_detail(html: str, url: str) -> ParsedDetail:
    soup = BeautifulSoup(html, "lxml")
    crumbs = [
        clean_text(li.get_text(" ")) for li in soup.select(".breadcrumb li, nav[aria-label=breadcrumb] li")
    ]
    crumbs = [c for c in crumbs if c]  # read before <nav> is stripped below
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    main = _main(soup)

    h1 = main.find("h1") or soup.find("h1")
    title = clean_text(h1.get_text(" ")) if isinstance(h1, Tag) else ""
    if not title:
        title = _meta(soup, "og:title", "twitter:title")
    if not title and soup.title:
        title = clean_text(soup.title.get_text())
    title = _SITE_SUFFIX.sub("", title).strip()

    date_iso = parse_date(_meta(soup, "article:published_time", "date", "DC.date", "pubdate"))
    if not date_iso:
        t = soup.find("time")
        if isinstance(t, Tag):
            date_iso = parse_date(str(t.get("datetime") or t.get_text(" ")))
    body_text = _block_text(main)
    if not date_iso:
        m = _PUBLISHED_LABEL.search(body_text)
        date_iso = parse_date(m.group(1)) if m else None
    if not date_iso:
        date_iso = parse_date(body_text[:2000])

    summary = _meta(soup, "description", "og:description")
    if not summary:
        for p in main.find_all("p"):
            text = clean_text(p.get_text(" "))
            if len(text) >= 60:
                summary = text
                break
    summary = summary[:600]

    category_raw = _meta(soup, "category", "article:section")
    if not category_raw and len(crumbs) >= 2:
        category_raw = crumbs[-2]

    def collect(scope: Tag) -> List[str]:
        seen: dict[str, None] = {}
        for a in scope.find_all("a", href=True):
            link = _abs(url, a.get("href"))
            if link and is_file_url(link):
                seen[link] = None
        return list(seen)

    file_links = collect(main) or collect(soup)  # type: ignore[arg-type]
    return ParsedDetail(
        title=title,
        date_published=date_iso,
        category_raw=category_raw,
        summary=summary,
        body_text=body_text[:200_000],
        file_links=file_links,
    )


def settings_listing_args(s: Settings) -> dict:
    return {
        "item_selector": s.item_selector,
        "next_selector": s.next_selector,
        "detail_regex": s.detail_url_regex,
    }
