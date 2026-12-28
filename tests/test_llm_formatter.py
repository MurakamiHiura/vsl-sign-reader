from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from app.llm_formatter import (
    VIETNAMESE_PROMPT,
    detect_llm_provider,
    format_vietnamese_text,
)


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)


def test_detect_llm_provider_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    assert detect_llm_provider() == "fallback"

    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    monkeypatch.setenv("GROQ_API_KEY", "")
    assert detect_llm_provider() == "fallback"

    monkeypatch.setenv("GROQ_API_KEY", "groq-test-key")
    assert detect_llm_provider() == "groq"

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    assert detect_llm_provider() == "gemini"


def test_format_vietnamese_text_empty_input_returns_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret-123")

    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await format_vietnamese_text("   ", client=client)

    res = asyncio.run(_run())
    assert called is False
    assert res.raw_text == "   "
    assert res.formatted_text == ""
    assert res.used_llm is False
    assert res.provider == "fallback"
    assert res.note == "Empty input"


def test_format_vietnamese_text_no_api_key_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    res = asyncio.run(format_vietnamese_text("  XIN CHAO  "))
    assert res.raw_text == "  XIN CHAO  "
    assert res.formatted_text == "XIN CHAO"
    assert res.used_llm is False
    assert res.provider == "fallback"
    assert res.note == "No LLM API key configured"


def test_format_vietnamese_text_gemini_success_uses_header_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    secret = "gemini-secret-xyz"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["header_key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "Xin chào"}]}}
                ]
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await format_vietnamese_text("  XIN CHAO ", client=client)

    res = asyncio.run(_run())
    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent"
    )
    assert secret not in str(captured["url"])
    assert captured["header_key"] == secret
    body = captured["body"]
    assert isinstance(body, dict)
    prompt_text = body["contents"][0]["parts"][0]["text"]
    assert VIETNAMESE_PROMPT in prompt_text
    assert "XIN CHAO" in prompt_text

    assert res.formatted_text == "Xin chào"
    assert res.used_llm is True
    assert res.provider == "gemini"
    assert res.note is None


def test_format_vietnamese_text_groq_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    secret = "groq-secret-abc"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "Tôi tên là An"}}
                ]
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await format_vietnamese_text("TOI TEN LA AN", client=client)

    res = asyncio.run(_run())
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert captured["auth"] == f"Bearer {secret}"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "llama-3.1-8b-instant"
    assert body["messages"][0]["content"] == VIETNAMESE_PROMPT
    assert body["messages"][1]["content"] == "TOI TEN LA AN"

    assert res.formatted_text == "Tôi tên là An"
    assert res.used_llm is True
    assert res.provider == "groq"
    assert res.note is None


@pytest.mark.parametrize("provider_env", ["GEMINI_API_KEY", "GROQ_API_KEY"])
def test_format_vietnamese_text_http_500_fallback_no_key_leak(
    monkeypatch: pytest.MonkeyPatch,
    provider_env: str,
) -> None:
    _clear_llm_env(monkeypatch)
    secret = "super-secret-token-999"
    monkeypatch.setenv(provider_env, secret)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"Upstream failure for {secret}")

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await format_vietnamese_text("  XIN CHAO  ", client=client)

    res = asyncio.run(_run())
    assert res.raw_text == "  XIN CHAO  "
    assert res.formatted_text == "XIN CHAO"
    assert res.used_llm is False
    assert res.provider == "fallback"
    assert res.note is not None
    assert "500" in res.note
    assert secret not in res.note


@pytest.mark.parametrize("provider_env", ["GEMINI_API_KEY", "GROQ_API_KEY"])
def test_format_vietnamese_text_read_timeout_fallback(
    monkeypatch: pytest.MonkeyPatch,
    provider_env: str,
) -> None:
    _clear_llm_env(monkeypatch)
    secret = "super-secret-timeout-key"
    monkeypatch.setenv(provider_env, secret)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(f"Timed out calling {request.url}", request=request)

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await format_vietnamese_text("CAM ON", timeout_s=0.5, client=client)

    res = asyncio.run(_run())
    assert res.formatted_text == "CAM ON"
    assert res.used_llm is False
    assert res.provider == "fallback"
    assert res.note is not None
    assert "timed out" in res.note.lower()
    assert secret not in res.note


def test_format_vietnamese_text_malformed_or_empty_response_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret-empty")

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": []})

    async def _run(handler_fn):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_fn)) as client:
            return await format_vietnamese_text("XIN CHAO", client=client)

    res_empty = asyncio.run(_run(empty_handler))
    assert res_empty.formatted_text == "XIN CHAO"
    assert res_empty.used_llm is False
    assert res_empty.provider == "fallback"
    assert res_empty.note is not None

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-valid-json")

    res_bad = asyncio.run(_run(bad_json_handler))
    assert res_bad.formatted_text == "XIN CHAO"
    assert res_bad.used_llm is False
    assert res_bad.provider == "fallback"
    assert res_bad.note is not None


def test_format_vietnamese_text_null_content_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run(handler_fn):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_fn)) as client:
            return await format_vietnamese_text("XIN CHAO", client=client)

    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret-null")

    def gemini_null_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": None}]}}]},
        )

    res_gemini = asyncio.run(_run(gemini_null_handler))
    assert res_gemini.formatted_text == "XIN CHAO"
    assert res_gemini.used_llm is False
    assert res_gemini.provider == "fallback"
    assert res_gemini.note == "Empty LLM response"

    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret-null")

    def groq_null_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": None}}]},
        )

    res_groq = asyncio.run(_run(groq_null_handler))
    assert res_groq.formatted_text == "XIN CHAO"
    assert res_groq.used_llm is False
    assert res_groq.provider == "fallback"
    assert res_groq.note == "Empty LLM response"


def test_format_vietnamese_text_gemini_auto_discovers_model_on_404(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.llm_formatter as llm_mod

    _clear_llm_env(monkeypatch)
    monkeypatch.setattr(llm_mod, "_cached_gemini_model", None)
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.studio-test-key")
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if request.method == "GET" and url.endswith("/v1beta/models"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-3.5-flash-lite",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/gemini-3.5-flash-tts",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                    ]
                },
            )
        if "gemini-2.5-flash:generateContent" in url:
            return httpx.Response(404, json={"error": {"message": "Not found"}})
        if "gemini-3.5-flash-lite:generateContent" in url:
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Xin chào, tôi tên Minh"}]}}]},
            )
        return httpx.Response(500)

    async def _run() -> object:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await format_vietnamese_text("XIN CHAO TOI TEN MINH", client=client)

    res = asyncio.run(_run())
    assert res.used_llm is True
    assert res.provider == "gemini"
    assert res.formatted_text == "Xin chào, tôi tên Minh"
    assert any("gemini-3.5-flash-lite:generateContent" in u for u in seen_urls)
    assert llm_mod._cached_gemini_model == "gemini-3.5-flash-lite"
