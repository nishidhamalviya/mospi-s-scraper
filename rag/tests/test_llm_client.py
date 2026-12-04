"""Groq/Ollama client behaviour against a mocked OpenAI-compatible server (no network)."""

import json

import httpx
import pytest

from common.config import Settings
from rag.llm import LLMError, OllamaClient

MSGS = [{"role": "user", "content": "hi"}]


def groq_settings(**kw):
    base = dict(
        _env_file=None,
        llm_provider="groq",
        groq_api_key=" gsk_test \n",
        llm_retry_max_wait_seconds=1.0,
        llm_health_cache_seconds=300,
    )
    base.update(kw)
    return Settings(**base)


def sse(*events):
    body = "".join(
        f"data: {json.dumps(e)}\n\n" if not isinstance(e, str) else f"data: {e}\n\n" for e in events
    )
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


def test_payload_and_auth_for_gpt_oss():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": " Answer "}, "finish_reason": "stop"}]}
        )

    c = OllamaClient(groq_settings(), transport=httpx.MockTransport(handler))
    assert c.chat(MSGS, 0.1) == "Answer"
    assert seen["auth"] == "Bearer gsk_test"  # whitespace stripped
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["body"]["reasoning_effort"] == "low" and seen["body"]["include_reasoning"] is False
    assert seen["body"]["max_completion_tokens"] == 1024


def test_non_reasoning_model_gets_no_reasoning_params():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    c = OllamaClient(
        groq_settings(groq_model="llama-3.3-70b-versatile"), transport=httpx.MockTransport(handler)
    )
    c.chat(MSGS, 0.1)
    assert "reasoning_effort" not in seen["body"] and "include_reasoning" not in seen["body"]


def test_missing_key_does_not_crash_construction():
    c = OllamaClient(Settings(_env_file=None, llm_provider="groq", groq_api_key=""))
    assert not c.configured and c.healthy() is False
    with pytest.raises(LLMError) as e:
        c.chat(MSGS, 0.1)
    assert e.value.kind == "not_configured"
    bad = OllamaClient(Settings(_env_file=None, llm_provider="openai"))
    assert not bad.configured


def test_stream_parsing_handles_empty_choices_null_content_and_done():
    def handler(request):
        return sse(
            {"choices": [{"delta": {"role": "assistant", "content": None}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": []},
            {"choices": [{"delta": {"content": " world"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "x_groq": {"usage": {"total_tokens": 9}}},
            "[DONE]",
        )

    c = OllamaClient(groq_settings(), transport=httpx.MockTransport(handler))
    assert "".join(c.stream(MSGS, 0.1)) == "Hello world"


def test_stream_error_event_and_empty_answer():
    c = OllamaClient(
        groq_settings(), transport=httpx.MockTransport(lambda r: sse({"error": {"message": "boom"}}))
    )
    with pytest.raises(LLMError, match="boom"):
        list(c.stream(MSGS, 0.1))
    c = OllamaClient(
        groq_settings(),
        transport=httpx.MockTransport(
            lambda r: sse({"choices": [{"delta": {}, "finish_reason": "length"}]}, "[DONE]")
        ),
    )
    with pytest.raises(LLMError, match="GROQ_MAX_COMPLETION_TOKENS"):
        list(c.stream(MSGS, 0.1))


def test_rate_limit_retries_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "TPM"}}, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    c = OllamaClient(groq_settings(), transport=httpx.MockTransport(handler))
    assert c.chat(MSGS, 0.1) == "ok" and calls["n"] == 2


def test_long_rate_limit_is_returned_not_waited():
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "TPM limit"}}, headers={"retry-after": "30"})

    c = OllamaClient(groq_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as e:
        c.chat(MSGS, 0.1)
    assert e.value.kind == "rate_limited" and e.value.retry_after == 30 and "TPM limit" in str(e.value)


def test_auth_error_is_not_retried_and_has_detail():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    c = OllamaClient(groq_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as e:
        list(c.stream(MSGS, 0.1))
    assert e.value.kind == "auth" and "Invalid API Key" in str(e.value) and calls["n"] == 1


def test_empty_non_stream_answer_is_an_error():
    c = OllamaClient(
        groq_settings(),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200, json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}
            )
        ),
    )
    with pytest.raises(LLMError, match="finish_reason=length"):
        c.chat(MSGS, 0.1)


def test_health_is_cached():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json={"data": [{"id": "openai/gpt-oss-20b"}]})

    c = OllamaClient(groq_settings(), transport=httpx.MockTransport(handler))
    assert all(c.healthy() for _ in range(5)) and calls["n"] == 1


def test_ollama_stream():
    def handler(request):
        lines = [{"message": {"content": "a"}}, {"message": {"content": "b"}, "done": True}]
        return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines))

    c = OllamaClient(Settings(_env_file=None, llm_provider="ollama"), transport=httpx.MockTransport(handler))
    assert "".join(c.stream(MSGS, 0.1)) == "ab"
