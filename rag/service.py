"""Orchestrates retrieve -> prompt -> generate -> cite. Kept free of FastAPI so it is easy to test."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Protocol

from common.config import Settings
from rag.prompt import NOT_FOUND, build_messages, format_citations, is_not_found
from rag.retriever import Retriever


class LLM(Protocol):
    def chat(self, messages: List[Dict[str, str]], temperature: float) -> str: ...

    def stream(self, messages: List[Dict[str, str]], temperature: float) -> Iterator[str]: ...

    def healthy(self) -> bool: ...


@dataclass
class Answer:
    answer: str
    citations: List[Dict[str, Any]] = field(default_factory=list)


class RagService:
    def __init__(self, settings: Settings, retriever: Retriever, llm: LLM):
        self.s, self.retriever, self.llm = settings, retriever, llm

    def ask(self, question: str, k: Optional[int] = None, temperature: Optional[float] = None) -> Answer:
        chunks = self.retriever.retrieve(question, k=k)
        if not chunks:
            return Answer(NOT_FOUND, [])
        messages, used = build_messages(question, chunks, self.s.max_context_chars)
        text = self.llm.chat(messages, self.s.temperature if temperature is None else temperature)
        return Answer(text, [] if is_not_found(text) else format_citations(used))

    def ask_stream(
        self, question: str, k: Optional[int] = None, temperature: Optional[float] = None
    ) -> Iterator[Dict[str, Any]]:
        """Yields events: citations (sources first, so the UI can show them), token*, done."""
        chunks = self.retriever.retrieve(question, k=k)
        if not chunks:
            yield {"type": "token", "text": NOT_FOUND}
            yield {"type": "done", "not_found": True}
            return
        messages, used = build_messages(question, chunks, self.s.max_context_chars)
        yield {"type": "citations", "citations": format_citations(used)}
        parts: List[str] = []
        for piece in self.llm.stream(messages, self.s.temperature if temperature is None else temperature):
            parts.append(piece)
            yield {"type": "token", "text": piece}
        yield {"type": "done", "not_found": is_not_found("".join(parts))}


def ndjson(events: Iterator[Dict[str, Any]]) -> Iterator[str]:
    for e in events:
        yield json.dumps(e, ensure_ascii=False) + "\n"
