"""A polite HTTP client: robots.txt, per-host rate limit, retries with backoff, size caps."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx

from common.config import Settings
from common.logging import get_logger

log = get_logger("scraper.http")
_RETRY_STATUS = {429, 500, 502, 503, 504}


class FetchError(Exception):
    def __init__(self, url: str, status: Optional[int], reason: str):
        super().__init__(f"{reason} (status={status}) for {url}")
        self.url, self.status, self.reason = url, status, reason


@dataclass
class FetchResult:
    url: str
    final_url: str
    status: int
    content: bytes = b""
    headers: Dict[str, str] = field(default_factory=dict)
    encoding: Optional[str] = None
    not_modified: bool = False

    def text(self) -> str:
        return self.content.decode(self.encoding or "utf-8", errors="replace")


class PoliteClient:
    def __init__(self, settings: Settings, transport: Optional[httpx.BaseTransport] = None):
        self.s = settings
        self._client = httpx.Client(
            headers={"User-Agent": settings.user_agent, "Accept": "*/*"},
            timeout=settings.request_timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )
        self._lock = threading.Lock()
        self._next_slot: Dict[str, float] = {}
        self._robots: Dict[str, Optional[RobotFileParser]] = {}
        self._pw_lock = threading.Lock()
        self._pw: Any = None
        self._browser: Any = None

    # ---------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self._client.close()
        if self._browser is not None:
            self._browser.close()
        if self._pw is not None:
            self._pw.stop()

    def __enter__(self) -> "PoliteClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- rate limiting
    def _wait(self, host: str, delay: float) -> None:
        with self._lock:  # reserve a time slot, sleep outside the lock
            now = time.monotonic()
            slot = max(now, self._next_slot.get(host, 0.0))
            self._next_slot[host] = slot + delay
        pause = slot - now
        if pause > 0:
            time.sleep(pause)

    # ------------------------------------------------------------------- robots
    def _robot_parser(self, url: str) -> Optional[RobotFileParser]:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        with self._lock:
            if origin in self._robots:
                return self._robots[origin]
        parser: Optional[RobotFileParser] = RobotFileParser()
        try:
            r = self._client.get(f"{origin}/robots.txt")
            if r.status_code == 200:
                parser.parse(r.text.splitlines())  # type: ignore[union-attr]
            elif 400 <= r.status_code < 500:
                parser = None  # no robots.txt => everything allowed
            else:
                log.warning(
                    "robots_unavailable_assuming_disallow", extra={"url": origin, "status": r.status_code}
                )
                parser.parse(["User-agent: *", "Disallow: /"])  # type: ignore[union-attr]
        except httpx.HTTPError as exc:
            log.warning("robots_fetch_failed_assuming_allow", extra={"url": origin, "error": str(exc)})
            parser = None
        with self._lock:
            self._robots[origin] = parser
        return parser

    def allowed(self, url: str) -> bool:
        if not self.s.respect_robots:
            return True
        parser = self._robot_parser(url)
        return True if parser is None else parser.can_fetch(self.s.user_agent, url)

    def _delay_for(self, url: str) -> float:
        delay = self.s.request_delay_seconds
        if self.s.respect_robots:
            parser = self._robot_parser(url)
            crawl_delay = parser.crawl_delay(self.s.user_agent) if parser else None
            if crawl_delay:
                delay = max(delay, float(crawl_delay))
        return delay

    # -------------------------------------------------------------------- fetch
    def get(
        self,
        url: str,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        max_bytes: Optional[int] = None,
    ) -> FetchResult:
        if not self.allowed(url):
            raise FetchError(url, None, "disallowed by robots.txt")
        headers: Dict[str, str] = {}
        if etag:
            headers["If-None-Match"] = etag
        if last_modified:
            headers["If-Modified-Since"] = last_modified
        host = urlparse(url).netloc
        last_reason, last_status = "unknown", None
        for attempt in range(self.s.max_retries + 1):
            self._wait(host, self._delay_for(url))
            retry_after: Optional[float] = None
            try:
                with self._client.stream("GET", url, headers=headers) as resp:
                    status = resp.status_code
                    if status == 304:
                        return FetchResult(url, str(resp.url), 304, not_modified=True)
                    if status in _RETRY_STATUS:
                        last_reason, last_status = "retryable status", status
                        ra = resp.headers.get("Retry-After", "")
                        retry_after = float(ra) if ra.isdigit() else None
                    elif status >= 400:
                        raise FetchError(url, status, "http error")
                    else:
                        buf = bytearray()
                        for chunk in resp.iter_bytes():
                            buf.extend(chunk)
                            if max_bytes and len(buf) > max_bytes:
                                raise FetchError(url, status, f"response exceeds {max_bytes} bytes")
                        log.info(
                            "fetched",
                            extra={"url": url, "status": status, "bytes": len(buf), "attempt": attempt + 1},
                        )
                        return FetchResult(
                            url=url,
                            final_url=str(resp.url),
                            status=status,
                            content=bytes(buf),
                            headers=dict(resp.headers),
                            encoding=resp.encoding,
                        )
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_reason, last_status = f"network error: {exc.__class__.__name__}", None
            if attempt < self.s.max_retries:
                backoff = retry_after or self.s.backoff_base_seconds * (2**attempt) + random.random()
                log.warning(
                    "retrying",
                    extra={
                        "url": url,
                        "status": last_status,
                        "attempt": attempt + 1,
                        "sleep_s": round(backoff, 2),
                    },
                )
                time.sleep(backoff)
        log.error("fetch_failed", extra={"url": url, "status": last_status, "reason": last_reason})
        raise FetchError(url, last_status, last_reason)

    def post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        max_bytes: int = 5_000_000,
    ) -> FetchResult:
        """Send a polite JSON POST request."""
        if not self.allowed(url):
            raise FetchError(url, None, "disallowed by robots.txt")

        host = urlparse(url).netloc
        last_reason, last_status = "unknown", None

        for attempt in range(self.s.max_retries + 1):
            self._wait(host, self._delay_for(url))
            retry_after = None

            try:
                with self._client.stream("POST", url, json=payload) as resp:
                    status = resp.status_code

                    if status in _RETRY_STATUS:
                        last_reason, last_status = "retryable status", status
                        ra = resp.headers.get("Retry-After", "")
                        retry_after = float(ra) if ra.isdigit() else None
                    elif status >= 400:
                        raise FetchError(url, status, "http error")
                    else:
                        buf = bytearray()
                        for chunk in resp.iter_bytes():
                            buf.extend(chunk)
                            if len(buf) > max_bytes:
                                raise FetchError(url, status, "response too large")

                        return FetchResult(
                            url=url,
                            final_url=str(resp.url),
                            status=status,
                            content=bytes(buf),
                            headers=dict(resp.headers),
                            encoding=resp.encoding,
                        )

            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_reason = f"network error: {exc.__class__.__name__}"
                last_status = None

            if attempt < self.s.max_retries:
                backoff = retry_after or (
                    self.s.backoff_base_seconds * (2**attempt) + random.random()
                )
                time.sleep(backoff)

        raise FetchError(url, last_status, last_reason)

    def get_html(
        self, url: str, etag: Optional[str] = None, last_modified: Optional[str] = None
    ) -> FetchResult:
        """Like get(), but renders with Playwright when USE_PLAYWRIGHT=true."""
        if not self.s.use_playwright:
            return self.get(url, etag=etag, last_modified=last_modified)
        if not self.allowed(url):
            raise FetchError(url, None, "disallowed by robots.txt")
        self._wait(urlparse(url).netloc, self._delay_for(url))
        try:
            with self._pw_lock:
                if self._browser is None:
                    from playwright.sync_api import sync_playwright  # lazy import

                    self._pw = sync_playwright().start()
                    self._browser = self._pw.chromium.launch()
                page = self._browser.new_page(user_agent=self.s.user_agent)
                try:
                    resp = page.goto(
                        url, wait_until="networkidle", timeout=int(self.s.request_timeout_seconds * 1000)
                    )
                    html = page.content()
                    status = resp.status if resp else 200
                finally:
                    page.close()
        except Exception as exc:  # noqa: BLE001 - playwright raises many types
            raise FetchError(url, None, f"render failed: {exc}") from exc
        if status >= 400:
            raise FetchError(url, status, "http error (rendered)")
        return FetchResult(url, url, status, html.encode("utf-8"), encoding="utf-8")
