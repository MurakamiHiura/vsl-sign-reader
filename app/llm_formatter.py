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
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_cached_gemini_model: str | None = None


def _get_env_trimmed(name: str) -> str:
    return os.getenv(name, "").strip()


def detect_llm_provider() -> Literal["gemini", "groq", "fallback"]:
    """Select the active LLM provider based on configured API key env vars."""
    if _get_env_trimmed("GEMINI_API_KEY"):
        return "gemini"
    if _get_env_trimmed("GROQ_API_KEY"):
        return "groq"
    return "fallback"


async def _discover_gemini_flash_models(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    timeout_s: float,
) -> list[str]:
    """Query active Gemini models, prioritizing stable flash-lite/flash variants."""
    response = await client.get(
        f"{_GEMINI_BASE_URL}/models",
        headers=headers,
        timeout=timeout_s,
    )
    response.raise_for_status()
    models = response.json().get("models", [])
    candidates: list[str] = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        name = str(entry.get("name", ""))
        if not name.startswith("models/"):
            continue
        short = name.removeprefix("models/")
        lower = short.lower()
        if "gemini" in lower and "flash" in lower and not any(
            skip in lower for skip in ("tts", "image", "audio", "embedding", "live")
        ):
            candidates.append(short)

    def _rank(name: str) -> tuple[int, int, str]:
        lower = name.lower()
        is_stable = 0 if any(tag in lower for tag in ("exp", "preview")) else 1
        is_lite = 1 if "lite" in lower else 0
        return (is_stable, is_lite, name)

    candidates.sort(key=_rank, reverse=True)
    return candidates


async def _call_gemini(
    client: httpx.AsyncClient,
    text: str,
    api_key: str,
    timeout_s: float,
) -> str:
    global _cached_gemini_model
    configured_model = _get_env_trimmed("GEMINI_MODEL")
    model = configured_model or _cached_gemini_model or _DEFAULT_GEMINI_MODEL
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
    url = f"{_GEMINI_BASE_URL}/models/{model}:generateContent"
    response = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
    if response.status_code in (404, 429) and not configured_model:
        discovered = await _discover_gemini_flash_models(client, headers, timeout_s)
        for candidate in discovered[:4]:
            if candidate == model:
                continue
            url = f"{_GEMINI_BASE_URL}/models/{candidate}:generateContent"
            retry = await client.post(
                url, json=payload, headers=headers, timeout=timeout_s
            )
            response = retry
            if retry.is_success:
                _cached_gemini_model = candidate
                break
            if retry.status_code not in (404, 429):
                break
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
