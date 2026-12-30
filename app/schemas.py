"""Định nghĩa cấu trúc dữ liệu đầu vào / đầu ra (Pydantic schemas) cho backend FastAPI.

Tổng quan:
    FastAPI sử dụng các lớp Pydantic `BaseModel` ở đây để tự động:
      1. Kiểm tra dữ liệu JSON gửi lên (tự trả lỗi HTTP 422 nếu thiếu trường,
         sai kiểu dữ liệu, chứa NaN/Inf hoặc vượt ngoài khoảng hợp lệ).
      2. Đảm bảo mọi phản hồi API trả về có cấu trúc JSON nhất quán.
      3. Tự động tạo trang tài liệu thử nghiệm API tương tác tại `/docs`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Cho phép import các module `vsl.*` trong thư mục `src/` khi chạy `uvicorn app.main:app`.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.landmarks import NUM_LANDMARKS


class TopPrediction(BaseModel):
    """Một phương án dự đoán nằm trong danh sách Top-3 chữ cái có xác suất cao nhất.

    Ví dụ JSON: `{"letter": "B", "confidence": 0.96}`
    """

    letter: str
    confidence: float


class PredictRequest(BaseModel):
    """Dữ liệu JSON gửi lên endpoint `POST /predict`.

    Các trường:
        landmarks: Đúng 21 khớp bàn tay, mỗi khớp là danh sách 3 số `[x, y, z]`
            tính theo mét (do MediaPipe `worldLandmarks` trên trình duyệt trích xuất).
        threshold: Ngưỡng tin cậy tùy chọn từ 0.0 đến 1.0. Nếu bỏ trống, server
            sẽ dùng `default_threshold` lưu sẵn trong mô hình.
    """

    landmarks: list[list[float]]
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    @field_validator("landmarks")
    @classmethod
    def validate_landmarks(cls, value: list[list[float]]) -> list[list[float]]:
        """Từ chối mọi payload không có đúng 21 điểm 3D với toàn bộ tọa độ hữu hạn."""
        if len(value) != NUM_LANDMARKS:
            raise ValueError(
                f"Expected {NUM_LANDMARKS} landmarks, got {len(value)}"
            )
        for idx, point in enumerate(value):
            if len(point) != 3:
                raise ValueError(
                    f"Landmark {idx} must have 3 coordinates, got {len(point)}"
                )
            if not all(math.isfinite(coord) for coord in point):
                raise ValueError(
                    f"Landmark {idx} contains non-finite coordinate(s)"
                )
        return value


class PredictResponse(BaseModel):
    """Kết quả JSON trả về từ `POST /predict`.

    Các trường:
        letter: Chữ cái/chữ số nhận diện được (vd `"B"`) nếu đủ tin cậy, hoặc `null` nếu không chắc chắn.
        uncertain: `True` khi `confidence < threshold` (giao diện sẽ hiện dấu "?").
        confidence: Xác suất cao nhất của mô hình (từ 0.0 đến 1.0).
        threshold: Ngưỡng tin cậy thực tế đã áp dụng cho lượt dự đoán này.
        top3: 3 ký hiệu có xác suất cao nhất.
        latency_ms: Thời gian suy luận trên server (mili-giây).
    """

    letter: str | None
    uncertain: bool
    confidence: float
    threshold: float
    top3: list[TopPrediction]
    latency_ms: float


class PredictImageResponse(PredictResponse):
    """Kết quả JSON trả về từ `POST /predict-image`.

    Kế thừa toàn bộ trường của `PredictResponse` và bổ sung `hand_detected` để
    giao diện phân biệt được "không thấy bàn tay trong ảnh" với "thấy tay nhưng không chắc chắn".
    """

    hand_detected: bool


class FormatTextRequest(BaseModel):
    """Dữ liệu JSON gửi lên `POST /format-text` chứa chuỗi chữ thô chưa có dấu."""

    raw_text: str


class FormatTextResponse(BaseModel):
    """Kết quả JSON trả về từ `POST /format-text`.

    Các trường:
        raw_text: Chuỗi không dấu ban đầu (vd `"XIN CHAO TOI TEN MINH"`).
        formatted_text: Câu tiếng Việt đã thêm dấu (vd `"Xin chào, tôi tên Minh."`),
            hoặc giữ nguyên chuỗi gốc nếu không gọi được LLM.
        used_llm: `True` nếu Gemini hoặc Groq xử lý thành công; `False` nếu chạy fallback.
        provider: Nguồn xử lý thực tế (`"gemini"`, `"groq"`, hoặc `"fallback"`).
        note: Ghi chú ngắn hiển thị trên giao diện khi rơi về chế độ dự phòng.
    """

    raw_text: str
    formatted_text: str
    used_llm: bool
    provider: Literal["gemini", "groq", "fallback"]
    note: str | None = None


class HealthResponse(BaseModel):
    """Kết quả JSON trả về từ `GET /health` để cập nhật các nhãn trạng thái trên giao diện."""

    # Cho phép đặt tên trường bắt đầu bằng `model_` mà không bị Pydantic cảnh báo.
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_name: str | None
    num_classes: int
    classes: list[str]
    default_threshold: float
    llm_provider: Literal["gemini", "groq", "fallback"]
