"""Streamlit chat UI: streaming answers, source snippets with links, k/temperature controls."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="MoSPI Q&A", page_icon="📊", layout="wide")
st.title("📊 MoSPI Q&A")
st.caption("Answers come only from scraped MoSPI content and always cite their sources.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks retrieved (k)", 1, 15, 5)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    show_snippets = st.checkbox("Show retrieved snippets", value=True)
    st.divider()
    try:
        h = httpx.get(f"{API_URL}/health", timeout=3).json()
        st.success(f"API {h.get('status', 'ok')} - {h['chunks']} chunks indexed")
        st.write("LLM:", "ready" if h["llm_ready"] else "model not ready (is it still downloading?)")
    except Exception:  # noqa: BLE001
        st.error("API unreachable")
    if st.button("Rebuild index"):
        token = os.getenv("INGEST_TOKEN", "")
        r = httpx.post(
            f"{API_URL}/ingest",
            json={"full": False},
            headers={"X-Ingest-Token": token} if token else {},
            timeout=900,
        )
        st.write(r.json())

if "history" not in st.session_state:
    st.session_state.history = []


def render_sources(citations: List[Dict[str, Any]]) -> None:
    if not citations:
        return
    st.markdown("**Sources**")
    for c in citations:
        pages = ", ".join(str(p) for p in c.get("pages") or [])
        st.markdown(
            f"- [{c['title']}]({c['url']})"
            + (f" - {c['date']}" if c.get("date") else "")
            + (f" (p. {pages})" if pages else "")
        )
        if show_snippets:
            with st.expander(f"Snippet (score {c['score']})"):
                st.write(c["snippet"])


def stream_answer(question: str) -> Iterator[Dict[str, Any]]:
    with httpx.stream(
        "POST",
        f"{API_URL}/ask/stream",
        timeout=None,
        json={"question": question, "k": k, "temperature": temperature},
    ) as r:
        if r.status_code != 200:
            r.read()
            raise RuntimeError(f"API error {r.status_code}: {r.text}")
        for line in r.iter_lines():
            if line:
                yield json.loads(line)


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and not msg.get("not_found"):
            render_sources(msg.get("citations", []))

if question := st.chat_input("Ask about MoSPI releases, e.g. 'What did the latest IIP release say?'"):
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        box, text, citations, not_found = st.empty(), "", [], False
        try:
            for event in stream_answer(question):
                if event["type"] == "citations":
                    citations = event["citations"]
                elif event["type"] == "token":
                    text += event["text"]
                    box.markdown(text + "▌")
                elif event["type"] == "done":
                    not_found = event.get("not_found", False)
                elif event["type"] == "error":
                    st.error(event["detail"])
            box.markdown(text)
            if not not_found:
                render_sources(citations)
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
    st.session_state.history.append(
        {"role": "assistant", "content": text, "citations": citations, "not_found": not_found}
    )
