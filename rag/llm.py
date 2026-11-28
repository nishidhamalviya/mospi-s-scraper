"""Minimal Ollama client (chat, streaming, health)."""

from __future__ import annotations

import json
from typing import Dict, Iterator, List, Optional

import httpx

from common.config import Settings


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, settings: Settings, transport: Optional[httpx.BaseTransport] = None):
        self.s = settings
        self._client = httpx.Client(
            base_url=settings.ollama_base_url, timeout=settings.ollama_timeout_seconds, transport=transport
        )
    def _payload(self, messages: List[Dict[str, str]], temperature: float, stream: bool) -> Dict[str, object]:
        return {
            "model": self.s.ollama_model,
            "messages": messages,
            "stream": stream,
            "keep_alive": "30m",
            "options": {
                "temperature": temperature,
                "num_ctx": self.s.ollama_num_ctx,
                "num_predict": 384,
            },
        }

    def chat(self, messages: List[Dict[str, str]], temperature: float) -> str:
        try:
            r = self._client.post("/api/chat", json=self._payload(messages, temperature, False))
            r.raise_for_status()
            return str(r.json()["message"]["content"]).strip()
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

    def stream(self, messages: List[Dict[str, str]], temperature: float) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST", "/api/chat", json=self._payload(messages, temperature, True)
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        return
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError(f"Ollama streaming failed: {exc}") from exc

    def healthy(self) -> bool:
        try:
            r = self._client.get("/api/tags", timeout=3)
            models = [m.get("name", "") for m in r.json().get("models", [])]
            wanted = self.s.ollama_model
            return r.status_code == 200 and any(
                m == wanted or m.split(":")[0] == wanted.split(":")[0] for m in models
            )
        except (httpx.HTTPError, ValueError):
            return False
