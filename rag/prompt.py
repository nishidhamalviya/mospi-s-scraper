"""Prompt construction + citation formatting."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from rag.retriever import RetrievedChunk

NOT_FOUND = "I don't have that in my data."

SYSTEM_PROMPT = (
    "Answer strictly from the provided context. If not found, say 'I don't have that in my data.' "
    "Include bullet citations with the source title and URL.\n\n"
    "You answer questions about statistical releases and publications of India's Ministry of Statistics "
    "and Programme Implementation (MoSPI). Never use outside knowledge, never guess numbers, and quote "
    "figures exactly as they appear in the context. Mention the reference period (month/year) for any "
    "statistic. If the context only partly answers the question, answer the supported part and say what "
    "is missing."
)


def build_messages(
    question: str, chunks: Sequence[RetrievedChunk], max_chars: int
) -> Tuple[List[Dict[str, str]], List[RetrievedChunk]]:
    """Build chat messages; returns the chunks that actually fit in the context window."""
    blocks: List[str] = []
    used: List[RetrievedChunk] = []
    total = 0
    for i, c in enumerate(chunks, start=1):
        loc = f", page {c.page}" if c.page and c.source_type in ("pdf", "table") else ""
        block = f"[{i}] Title: {c.title}\nURL: {c.url}\nDate: {c.date_published or 'n/a'}{loc}\n{c.text}"
        if used and total + len(block) > max_chars:
            break
        blocks.append(block)
        used.append(c)
        total += len(block)
    context = "\n\n---\n\n".join(blocks)
    user = (
        f"Context:\n{context}\n\n====\nQuestion: {question}\n\n"
        "Answer using only the context above. Finish with a 'Sources:' section of bullets in the form "
        "'- <title> - <url>' listing only the sources you used."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}], used


def is_not_found(answer: str) -> bool:
    norm = answer.replace("\u2019", "'").lower()
    return "don't have that in my data" in norm


def format_citations(chunks: Sequence[RetrievedChunk], snippet_chars: int = 320) -> List[Dict[str, Any]]:
    """One citation per document (first/best chunk wins); order = retrieval order.

    ``pages`` lists the PDF pages of every chunk that was put in the prompt for that document, so a reader
    can verify a figure in the source file.
    """
    seen: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        page = c.page if c.page and c.source_type in ("pdf", "table") else None
        if c.doc_id in seen:
            seen[c.doc_id]["chunk_ids"].append(c.chunk_id)
            if page is not None and page not in seen[c.doc_id]["pages"]:
                seen[c.doc_id]["pages"].append(page)
            continue
        snippet = c.text if len(c.text) <= snippet_chars else c.text[:snippet_chars].rsplit(" ", 1)[0] + "..."
        seen[c.doc_id] = {
            "title": c.title,
            "url": c.url,
            "date": c.date_published,
            "category": c.category,
            "score": round(c.score, 4),
            "snippet": snippet,
            "chunk_ids": [c.chunk_id],
            "pages": [] if page is None else [page],
        }
    return list(seen.values())
