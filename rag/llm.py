"""LLM client supporting local Ollama and hosted Groq (OpenAI-compatible API).

Errors are raised as ``LLMError`` with a ``kind`` so the API can return an honest status code:

* ``not_configured`` -> 503 (e.g. GROQ_API_KEY missing)      * ``rate_limited`` -> 429 (+ Retry-After)
* ``timeout``        -> 504                                   * ``auth`` / ``bad_request`` / ``upstream`` -> 502

Previously *every* LLM failure (bad key, Groq 429, decommissioned model) surfaced as a bare 502, which is
indistinguishable from a Render proxy 502 / crashed instance.
"""

from __future__ import annotations

import json
import random
import threading
import time
from typing import Any, Dict, Iterator, List, Optional

import httpx

from common.config import Settings
from common.logging import get_logger

log = get_logger("rag.llm")

_RETRY_STATUS = {429, 500, 502, 503, 504}
# Only these model families accept `reasoning_effort` / `include_reasoning` on Groq; sending them to e.g.
# llama-3.3-70b-versatile is rejected with a 400.
_REASONING_MODELS = ("gpt-oss",)


class LLMError(RuntimeError):
    def __init__(
        self,
        message: str,
        kind: str = "upstream",
        status: Optional[int] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.kind, self.status, self.retry_after = kind, status, retry_after


def _error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        err = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(err, dict):
            return str(err.get("message") or err.get("error") or err)[:500]
        return str(err)[:500]
    except ValueError:
        return response.text[:500]


def _retry_after(response: httpx.Response) -> Optional[float]:
    value = response.headers.get("retry-after", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _status_error(response: httpx.Response, provider: str) -> LLMError:
    status = response.status_code
    detail = _error_detail(response)
    if status == 429:
        wait = _retry_after(response)
        return LLMError(
            f"{provider} rate limit reached: {detail}", "rate_limited", status, 10.0 if wait is None else wait
        )
    if status in (401, 403):
        return LLMError(f"{provider} rejected the API key ({status}): {detail}", "auth", status)
    if status in (400, 404, 413, 422):
        return LLMError(f"{provider} rejected the request ({status}): {detail}", "bad_request", status)
    return LLMError(f"{provider} error {status}: {detail}", "upstream", status)


class OllamaClient:
    """Name kept for backwards compatibility; handles both providers (see ``LLMClient`` alias)."""

    def __init__(self, settings: Settings, transport: Optional[httpx.BaseTransport] = None):
        self.s = settings
        self.provider = settings.llm_provider.strip().lower()
        self.config_error: Optional[str] = None

        if self.provider == "groq":
            self.model = settings.groq_model.strip()
            self.base_url = settings.groq_base_url.strip()
            self.api_key = settings.groq_api_key.strip()  # pasted keys often carry a trailing newline/space
            if not self.api_key:
                self.config_error = "GROQ_API_KEY is not set (LLM_PROVIDER=groq)."
            timeout = httpx.Timeout(settings.groq_timeout_seconds, connect=10.0)
            headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        elif self.provider == "ollama":
            self.model = settings.ollama_model.strip()
            self.base_url = settings.ollama_base_url.strip()
            self.api_key = ""
            timeout = httpx.Timeout(settings.ollama_timeout_seconds, connect=10.0)
            headers = {}
        else:  # report it via /health and 503s instead of crashing the whole service
            self.config_error = f"Unsupported LLM_PROVIDER={self.provider!r} (use 'groq' or 'ollama')."
            self.model, self.base_url, self.api_key = "", "http://invalid.local", ""
            timeout, headers = httpx.Timeout(5.0), {}

        self._client = httpx.Client(
            base_url=self.base_url, timeout=timeout, transport=transport, headers=headers
        )
        self._health: Optional[bool] = None
        self._health_at = 0.0
        self._health_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    @property
    def configured(self) -> bool:
        return self.config_error is None

    @property
    def _endpoint(self) -> str:
        return "/chat/completions" if self.provider == "groq" else "/api/chat"

    def _require_config(self) -> None:
        if self.config_error:
            raise LLMError(self.config_error, "not_configured")

    def _payload(self, messages: List[Dict[str, str]], temperature: float, stream: bool) -> Dict[str, object]:
        if self.provider == "groq":
            payload: Dict[str, object] = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_completion_tokens": self.s.groq_max_completion_tokens,
                "stream": stream,
            }
            if any(tag in self.model.lower() for tag in _REASONING_MODELS):
                # reasoning tokens share the max_completion_tokens budget: keep effort low, hide reasoning
                if self.s.groq_reasoning_effort:
                    payload["reasoning_effort"] = self.s.groq_reasoning_effort
                payload["include_reasoning"] = False
            return payload

        return {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_ctx": self.s.ollama_num_ctx,
                "num_predict": self.s.ollama_num_predict,
            },
        }

    def _sleep_before_retry(self, attempt: int, err: LLMError) -> bool:
        """Sleep and return True if another attempt is worthwhile."""
        if attempt >= self.s.llm_max_retries:
            return False
        if err.kind not in ("rate_limited", "upstream", "timeout"):
            return False
        wait = err.retry_after if err.retry_after is not None else 1.0 * (2**attempt) + random.random()
        if wait > self.s.llm_retry_max_wait_seconds:
            return False  # do not hold a request open for a long rate-limit window; tell the client
        log.warning("llm_retry", extra={"attempt": attempt + 1, "kind": err.kind, "sleep_s": round(wait, 2)})
        time.sleep(wait)
        return True

    @staticmethod
    def _transport_error(exc: Exception) -> LLMError:
        if isinstance(exc, httpx.TimeoutException):
            return LLMError(f"LLM request timed out: {exc.__class__.__name__}", "timeout")
        return LLMError(f"LLM connection failed: {exc}", "upstream")

    # --------------------------------------------------------------------- chat
    def chat(self, messages: List[Dict[str, str]], temperature: float) -> str:
        self._require_config()
        attempt = 0
        while True:
            try:
                response = self._client.post(self._endpoint, json=self._payload(messages, temperature, False))
                if response.status_code >= 400:
                    raise _status_error(response, self.provider)
                return self._parse_chat(response.json())
            except LLMError as llm_err:
                if not self._sleep_before_retry(attempt, llm_err):
                    raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                net_err = self._transport_error(exc)
                if not self._sleep_before_retry(attempt, net_err):
                    raise net_err from exc
            except ValueError as exc:  # invalid JSON
                raise LLMError(f"LLM returned invalid JSON: {exc}") from exc
            attempt += 1

    def _parse_chat(self, data: Dict[str, Any]) -> str:
        try:
            if self.provider == "groq":
                choice = data["choices"][0]
                content = (choice.get("message") or {}).get("content") or ""
                if not content.strip():
                    reason = choice.get("finish_reason")
                    hint = (
                        " (output budget used up - raise GROQ_MAX_COMPLETION_TOKENS)"
                        if reason == "length"
                        else ""
                    )
                    raise LLMError(f"LLM returned an empty answer, finish_reason={reason}{hint}")
                return str(content).strip()
            return str(data["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected LLM response shape: {exc}") from exc

    # ------------------------------------------------------------------- stream
    def stream(self, messages: List[Dict[str, str]], temperature: float) -> Iterator[str]:
        self._require_config()
        attempt = 0
        while True:
            yielded = False
            try:
                with self._client.stream(
                    "POST", self._endpoint, json=self._payload(messages, temperature, True)
                ) as response:
                    if response.status_code >= 400:
                        response.read()
                        raise _status_error(response, self.provider)
                    parse = self._iter_groq if self.provider == "groq" else self._iter_ollama
                    for piece in parse(response):
                        yielded = True
                        yield piece
                return
            except LLMError as llm_err:
                if yielded or not self._sleep_before_retry(attempt, llm_err):
                    raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                net_err = self._transport_error(exc)
                if yielded or not self._sleep_before_retry(attempt, net_err):
                    raise net_err from exc
            attempt += 1

    @staticmethod
    def _iter_groq(response: httpx.Response) -> Iterator[str]:
        """OpenAI-style SSE: ``data: {json}`` lines, terminated by ``data: [DONE]``."""
        finish_reason = None
        produced = False
        for line in response.iter_lines():
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue  # blank keep-alives, ``event:`` / ``id:`` lines
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                data = json.loads(body)
            except ValueError as exc:
                raise LLMError(f"LLM stream sent invalid JSON: {body[:200]}") from exc
            if isinstance(data, dict) and data.get("error"):
                err = data["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise LLMError(f"groq stream error: {msg}")
            choices = data.get("choices") or []  # usage-only chunks carry an empty list
            if not choices:
                continue
            choice = choices[0] or {}
            piece = (choice.get("delta") or {}).get("content")
            if piece:
                produced = True
                yield piece
            finish_reason = choice.get("finish_reason") or finish_reason
        if not produced:
            hint = (
                " (output budget used up - raise GROQ_MAX_COMPLETION_TOKENS)"
                if finish_reason == "length"
                else ""
            )
            raise LLMError(f"LLM stream ended without an answer, finish_reason={finish_reason}{hint}")

    @staticmethod
    def _iter_ollama(response: httpx.Response) -> Iterator[str]:
        for line in response.iter_lines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except ValueError as exc:
                raise LLMError(f"LLM stream sent invalid JSON: {line[:200]}") from exc
            if data.get("error"):
                raise LLMError(f"ollama error: {data['error']}")
            piece = (data.get("message") or {}).get("content", "")
            if piece:
                yield piece
            if data.get("done"):
                return

    # ------------------------------------------------------------------- health
    def _probe(self) -> bool:
        if not self.configured:
            return False
        try:
            if self.provider == "groq":
                response = self._client.get("/models", timeout=10)
                if response.status_code != 200:
                    log.warning("llm_health_failed", extra={"status": response.status_code})
                    return False
                models = [m.get("id", "") for m in response.json().get("data", [])]
                if self.model not in models:
                    log.warning("llm_model_not_available", extra={"model": self.model})
                    return False
                return True
            response = self._client.get("/api/tags", timeout=3)
            names = [m.get("name", "") for m in response.json().get("models", [])]
            return response.status_code == 200 and any(
                n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names
            )
        except (httpx.HTTPError, ValueError):
            return False

    def healthy(self, max_age: Optional[float] = None) -> bool:
        """Cached probe: health checks must not call Groq (rate limits, latency) on every hit."""
        max_age = self.s.llm_health_cache_seconds if max_age is None else max_age
        now = time.monotonic()
        with self._health_lock:
            if self._health is not None and now - self._health_at < max_age:
                return self._health
        result = self._probe()
        with self._health_lock:
            self._health, self._health_at = result, time.monotonic()
        return result

    def close(self) -> None:
        self._client.close()


LLMClient = OllamaClient
