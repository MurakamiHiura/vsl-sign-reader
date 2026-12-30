"""Khôi phục dấu tiếng Việt bất đồng bộ qua Gemini hoặc Groq REST API có cơ chế dự phòng an toàn.

Tổng quan:
    Khi người dùng đánh vần từng chữ cái bằng thủ ngữ, kết quả thu được là chuỗi không dấu:
        "XIN CHAO TOI TEN MINH"
    Khi bấm nút "Thêm dấu tiếng Việt", endpoint `POST /format-text` gọi module này
    để gửi chuỗi thô sang LLM (ưu tiên Google Gemini, nếu không có key thì thử Groq)
    nhằm khôi phục lại câu tiếng Việt tự nhiên:
        "Xin chào, tôi tên Minh."

    Cơ chế an toàn (Fallback):
        Tính năng này KHÔNG BAO GIỜ làm sập ứng dụng. Nếu chưa cài API key, mất mạng,
        quá thời gian chờ (8 giây) hoặc hết hạn mức API, hàm sẽ nhẹ nhàng trả về lại
        nguyên văn bản thô kèm ghi chú trạng thái rõ ràng.
"""

from __future__ import annotations

import os
from typing import Literal

import httpx

from app.schemas import FormatTextResponse

# Câu lệnh hệ thống gửi cho LLM: chỉ khôi phục dấu tiếng Việt, sửa lỗi đánh vần nhẹ,
# không bịa thêm nội dung và không giải thích dài dòng.
VIETNAMESE_PROMPT = (
    "Khôi phục dấu tiếng Việt và sửa lỗi đánh vần nhẹ cho chuỗi chữ cái thủ ngữ sau. "
    "Không thêm ý mới, không giải thích, chỉ trả về duy nhất câu tiếng Việt đã sửa."
)

_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
# Lưu nhớ tên model Gemini đang hoạt động tốt để các lần bấm sau không phải quét lại `/v1beta/models`.
_cached_gemini_model: str | None = None


def _get_env_trimmed(name: str) -> str:
    """Đọc biến môi trường và cắt khoảng trắng hai đầu (trả về chuỗi rỗng nếu chưa đặt)."""
    return os.getenv(name, "").strip()


def detect_llm_provider() -> Literal["gemini", "groq", "fallback"]:
    """Xác định nhà cung cấp LLM đang được kích hoạt dựa theo biến môi trường.

    Thứ tự ưu tiên:
        1. Có `GEMINI_API_KEY` -> `"gemini"`
        2. Có `GROQ_API_KEY`   -> `"groq"`
        3. Không có key nào    -> `"fallback"` (chạy ngoại tuyến, giữ nguyên văn bản thô)
    """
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
    """Hỏi API `/v1beta/models` của Google để tự tìm các model Gemini Flash văn bản đang hoạt động.

    Tại sao cần hàm này:
        Google thường xuyên ngừng hỗ trợ các mã model cũ (trả lỗi 404) hoặc giới hạn
        lượt gọi trên một model cụ thể (trả lỗi 429). Khi model mặc định bị 404/429,
        hàm tự lấy danh sách model còn sống, bỏ qua các bản âm thanh/ảnh/embedding
        và ưu tiên các bản `flash-lite` -> `flash` ổn định.
    """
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
        """Khóa sắp xếp: ưu tiên bản ổn định (không phải exp/preview) và bản lite hạn mức cao."""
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
    """Gọi Google Gemini REST API để khôi phục dấu tiếng Việt.

    Các bước:
        1. Tạo payload JSON với `temperature=0.1` (độ sáng tạo thấp để giữ sát chữ gốc).
        2. Truyền API key an toàn qua HTTP header `x-goog-api-key` (không gắn lên URL).
        3. Nếu gặp 404 (model ngừng hỗ trợ) hoặc 429 (hết quota) và người dùng không cố định
           `GEMINI_MODEL`, tự động thử tối đa 4 model Flash khả dụng và ghi nhớ model thành công.
        4. Ghép các đoạn văn bản kết quả và trả về.
    """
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
    # Truyền API key trong header thay vì query string trên URL để tránh lộ khóa trong log lỗi.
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
    """Gọi Groq Chat Completions API (chuẩn tương thích OpenAI) làm nhà cung cấp dự phòng."""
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
    """Hàm chính: khôi phục dấu tiếng Việt và luôn đảm bảo trả về kết quả an toàn không văng lỗi.

    Tham số:
        raw_text: Chuỗi chữ cái chưa có dấu (vd `"XIN CHAO"`).
        timeout_s: Thời gian chờ tối đa tính bằng giây (mặc định: 8 giây).
        client: Đối tượng `httpx.AsyncClient` tùy chọn (dùng để giả lập mạng trong unit test).

    Trả về:
        `FormatTextResponse` luôn hợp lệ (nếu lỗi sẽ trả lại chuỗi gốc với `provider="fallback"`).
    """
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
        """Điều phối sang Gemini hoặc Groq bằng client HTTP bất đồng bộ đang dùng."""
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

    # Bắt toàn bộ lỗi mạng, hết giờ, mã HTTP lỗi hoặc JSON sai định dạng để lùi về fallback.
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
