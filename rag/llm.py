
"""LLM client supporting local Ollama and hosted Groq."""

from __future__ import annotations

import json
from typing import Dict, Iterator, List, Optional

import httpx

from common.config import Settings


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        settings: Settings,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.s = settings
        self.provider = settings.llm_provider.lower()

        if self.provider == "groq":
            self.base_url = settings.groq_base_url
            self.api_key = settings.groq_api_key
            if not self.api_key:
                raise LLMError("GROQ_API_KEY is required when using Groq.")
        elif self.provider == "ollama":
            self.base_url = settings.ollama_base_url
            self.api_key = ""
        else:
            raise LLMError(f"Unsupported LLM provider: {self.provider}")

        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=settings.ollama_timeout_seconds,
            transport=transport,
            headers=(
                {"Authorization": f"Bearer {self.api_key}"}
                if self.provider == "groq"
                else {}
            ),
        )

    def _payload(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        stream: bool,
    ) -> Dict[str, object]:
        if self.provider == "groq":
            return {
                "model": self.s.groq_model,
                "messages": messages,
                "temperature": temperature,
                "max_completion_tokens": 1024,
                "reasoning_effort": "low",
                "include_reasoning": False,
                "stream": stream,
            }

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
        endpoint = (
            "/chat/completions"
            if self.provider == "groq"
            else "/api/chat"
        )

        try:
            response = self._client.post(
                endpoint,
                json=self._payload(messages, temperature, False),
            )
            response.raise_for_status()
            data = response.json()

            if self.provider == "groq":
                content = str(data["choices"][0]["message"]["content"]).strip()
                
                return content

            return str(data["message"]["content"]).strip()

        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

    def stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
    ) -> Iterator[str]:
        endpoint = (
            "/chat/completions"
            if self.provider == "groq"
            else "/api/chat"
        )

        try:
            with self._client.stream(
                "POST",
                endpoint,
                json=self._payload(messages, temperature, True),
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines():
                    if not line:
                        continue

                    if self.provider == "groq":
                        if line == "data: [DONE]":
                            return
                        if not line.startswith("data: "):
                            continue
                        data = json.loads(line[6:])
                        piece = (
                            data.get("choices", [{}])[0]
                            .get("delta", {})
                            .get("content", "")
                        )
                    else:
                        data = json.loads(line)
                        piece = data.get("message", {}).get("content", "")
                        if data.get("done"):
                            if piece:
                                yield piece
                            return

                    if piece:
                        yield piece

        except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
            raise LLMError(f"LLM streaming failed: {exc}") from exc

    def healthy(self) -> bool:
        try:
            if self.provider == "groq":
                response = self._client.get("/models", timeout=10)
                response.raise_for_status()
                models = [
                    model.get("id", "")
                    for model in response.json().get("data", [])
                ]
                return self.s.groq_model in models

            response = self._client.get("/api/tags", timeout=3)
            models = [
                model.get("name", "")
                for model in response.json().get("models", [])
            ]
            wanted = self.s.ollama_model
            return response.status_code == 200 and any(
                model == wanted or model.split(":")[0] == wanted.split(":")[0]
                for model in models
            )

        except (httpx.HTTPError, ValueError):
            return False
