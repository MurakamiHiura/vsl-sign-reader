"""Resilient async Vietnamese diacritic restoration via Gemini or Groq REST APIs."""

from __future__ import annotations

import os
from typing import Literal

import httpx

from app.schemas import FormatTextResponse

VIETNAMESE_PROMPT = (
    "Khôi phục dấu tiếng Việt và sửa lỗi đánh vần nhẹ cho chuỗi chữ cái thủ ngữ sau. "
    "Không thêm ý mới, không giải thích, chỉ trả về duy nhất câu tiếng Việt đã sửa."
)

_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"


def _get_env_trimmed(name: str) -> str:
    return os.getenv(name, "").strip()


def detect_llm_provider() -> Literal["gemini", "groq", "fallback"]:
    """Select the active LLM provider based on configured API key env vars."""
    if _get_env_trimmed("GEMINI_API_KEY"):
        return "gemini"
    if _get_env_trimmed("GROQ_API_KEY"):
        return "groq"
    return "fallback"


async def _call_gemini(
    client: httpx.AsyncClient,
    text: str,
    api_key: str,
    timeout_s: float,
) -> str:
    model = _get_env_trimmed("GEMINI_MODEL") or _DEFAULT_GEMINI_MODEL
    if api_key.startswith("AQ."):
        url = (
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
            f"{model}:generateContent"
        )
    else:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": f"{VIETNAMESE_PROMPT}\n\n{text}"},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.1},
    }
    # Pass API key in header rather than URL query params so secrets cannot
    # appear in HTTP client error messages or URL logs.
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    response = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
    response.raise_for_status()
    data = response.json()
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(
        part["text"]
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()


async def _call_groq(
    client: httpx.AsyncClient,
    text: str,
    api_key: str,
    timeout_s: float,
) -> str:
    model = _get_env_trimmed("GROQ_MODEL") or _DEFAULT_GROQ_MODEL
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": VIETNAMESE_PROMPT},
            {"role": "user", "content": text},
        ],
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
    response.raise_for_status()
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        return ""
    return content.strip()


async def format_vietnamese_text(
    raw_text: str,
    timeout_s: float = 8.0,
    client: httpx.AsyncClient | None = None,
) -> FormatTextResponse:
    """Restore Vietnamese diacritics safely, falling back cleanly on any failure."""
    cleaned = raw_text.strip()
    if not cleaned:
        return FormatTextResponse(
            raw_text=raw_text,
            formatted_text="",
            used_llm=False,
            provider="fallback",
            note="Empty input",
        )

    provider = detect_llm_provider()
    if provider == "fallback":
        return FormatTextResponse(
            raw_text=raw_text,
            formatted_text=cleaned,
            used_llm=False,
            provider="fallback",
            note="No LLM API key configured",
        )

    async def _invoke(active_client: httpx.AsyncClient) -> str:
        if provider == "gemini":
            return await _call_gemini(
                active_client,
                cleaned,
                _get_env_trimmed("GEMINI_API_KEY"),
                timeout_s,
            )
        return await _call_groq(
            active_client,
            cleaned,
            _get_env_trimmed("GROQ_API_KEY"),
            timeout_s,
        )

    try:
        if client is not None:
            formatted = await _invoke(client)
        else:
            async with httpx.AsyncClient(timeout=timeout_s) as owned_client:
                formatted = await _invoke(owned_client)
    except httpx.TimeoutException:
        note = "LLM request timed out"
    except httpx.HTTPStatusError as exc:
        note = f"LLM HTTP {exc.response.status_code}"
    except httpx.RequestError as exc:
        note = f"LLM network error ({type(exc).__name__})"
    except (ValueError, KeyError, IndexError, TypeError):
        note = "Invalid LLM response"
    except Exception as exc:
        note = f"LLM fallback ({type(exc).__name__})"
    else:
        if not formatted:
            return FormatTextResponse(
                raw_text=raw_text,
                formatted_text=cleaned,
                used_llm=False,
                provider="fallback",
                note="Empty LLM response",
            )
        return FormatTextResponse(
            raw_text=raw_text,
            formatted_text=formatted,
            used_llm=True,
            provider=provider,
            note=None,
        )

    return FormatTextResponse(
        raw_text=raw_text,
        formatted_text=cleaned,
        used_llm=False,
        provider="fallback",
        note=note,
    )
