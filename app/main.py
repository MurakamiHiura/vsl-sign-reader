"""Backend FastAPI tách biệt cho ứng dụng đọc thủ ngữ VSL theo thời gian thực.

Tổng quan:
    Đây là máy chủ web trung tâm kết nối toàn bộ hệ thống. Nó cung cấp 4 API REST
    (tự sinh trang tài liệu thử nghiệm tại `/docs`) và phục vụ giao diện web tại `/`:
      - `GET  /health`        -> Báo trạng thái server, mô hình AI và nhà cung cấp LLM.
      - `POST /predict`       -> API thời gian thực tốc độ cao: nhận 21x3 tọa độ bàn tay
                                 từ trình duyệt, trả về chữ dự đoán + Top-3 trong ~2 ms.
      - `POST /predict-image` -> API dự phòng: nhận ảnh bàn tay tải lên (tối đa 10 MB),
                                 chạy MediaPipe phía server + phân loại, trả kết quả.
      - `POST /format-text`   -> Gửi văn bản không dấu sang Gemini/Groq để thêm dấu tiếng Việt.
      - `GET  /` & `/static`  -> Phục vụ giao diện HTML/CSS/JS và file MediaPipe ngoại tuyến.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

# Đảm bảo import được `src/vsl` ngay cả khi khởi chạy bằng `uvicorn app.main:app`.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app.llm_formatter import detect_llm_provider, format_vietnamese_text
from app.predictor import VSLPredictor
from app.schemas import (
    FormatTextRequest,
    FormatTextResponse,
    HealthResponse,
    PredictImageResponse,
    PredictRequest,
    PredictResponse,
)
from vsl.mediapipe_extractor import HandWorldExtractor

logger = logging.getLogger(__name__)

# Đường dẫn mặc định (có thể ghi đè bằng biến môi trường hoặc tham số trong unit test).
_DEFAULT_MODEL_PATH = "models/vsl_model.joblib"
_DEFAULT_LANDMARKER_PATH = "static/models/hand_landmarker.task"
_DEFAULT_STATIC_DIR = "static"
_DEFAULT_THRESHOLD = 0.70
# Giới hạn dung lượng ảnh tải lên tối đa 10 MB để tránh tràn RAM server.
_MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _resolve_env_path(env_name: str, default_value: str) -> Path:
    """Lấy đường dẫn từ biến môi trường `env_name`, nếu không có thì dùng `default_value`."""
    raw = os.getenv(env_name, "").strip()
    return Path(raw) if raw else Path(default_value)


def create_app(
    model_path: Path | None = None,
    landmarker_path: Path | None = None,
    extractor: Any | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Hàm nhà máy (factory) khởi tạo và cấu hình ứng dụng FastAPI.

    Tại sao viết hàm `create_app(...)` thay vì khai báo cố định ở mức toàn cục:
        Giúp các bài kiểm thử tự động dễ dàng tạo server cô lập với mô hình giả,
        trường hợp thiếu file mô hình, hoặc bộ trích xuất giả lập mà không ảnh hưởng
        đến file thật.

    Tham số:
        model_path: Đường dẫn tùy chọn tới `vsl_model.joblib`.
        landmarker_path: Đường dẫn tùy chọn tới `hand_landmarker.task`.
        extractor: Bộ trích xuất bàn tay tùy chọn (dùng trong unit test).
        static_dir: Thư mục chứa giao diện `index.html`, CSS và JS.

    Trả về:
        Đối tượng `FastAPI` đã cấu hình đầy đủ để `uvicorn` chạy.
    """
    resolved_model_path = (
        _resolve_env_path("VSL_MODEL_PATH", _DEFAULT_MODEL_PATH)
        if model_path is None
        else Path(model_path)
    )
    resolved_landmarker_path = (
        _resolve_env_path("HAND_LANDMARKER_PATH", _DEFAULT_LANDMARKER_PATH)
        if landmarker_path is None
        else Path(landmarker_path)
    )
    resolved_static_dir = (
        Path(_DEFAULT_STATIC_DIR) if static_dir is None else Path(static_dir)
    )

    # Nạp mô hình đã huấn luyện nếu có; nếu thiếu file, server vẫn khởi động bình thường
    # để `/health` báo `model_loaded: false` và giao diện hiển thị cảnh báo rõ ràng.
    predictor: VSLPredictor | None = None
    if resolved_model_path.is_file():
        try:
            predictor = VSLPredictor.load(resolved_model_path)
        except FileNotFoundError:
            predictor = None
    else:
        logger.warning(
            "VSL model bundle not found at %s; starting without loaded model",
            resolved_model_path,
        )

    # Chỉ khởi tạo MediaPipe phía server khi có yêu cầu gọi `/predict-image` (lazy init),
    # bọc trong `threading.Lock` vì MediaPipe C++ không an toàn khi nhiều luồng gọi cùng lúc.
    extractor_lock = threading.Lock()
    active_extractor: Any | None = extractor
    owns_extractor = False

    def _extract_landmarks(bgr_image: np.ndarray) -> np.ndarray | None:
        """Trích xuất 21x3 điểm mốc bàn tay an toàn theo luồng từ ảnh BGR tải lên."""
        nonlocal active_extractor, owns_extractor
        with extractor_lock:
            if active_extractor is None:
                if not resolved_landmarker_path.is_file():
                    raise FileNotFoundError(
                        f"HandLandmarker model not found: {resolved_landmarker_path}"
                    )
                active_extractor = HandWorldExtractor(resolved_landmarker_path)
                owns_extractor = True
            return active_extractor.extract_from_bgr(bgr_image)

    def _run_image_inference(
        data: bytes,
        threshold: float | None,
        active_predictor: VSLPredictor,
    ) -> PredictImageResponse:
        """Giải mã byte ảnh tải lên, tìm tọa độ bàn tay bằng MediaPipe rồi phân loại ký hiệu.

        Chạy trong threadpool (`run_in_threadpool`) để tác vụ nặng CPU (OpenCV + MediaPipe)
        không làm nghẽn vòng lặp bất đồng bộ chính của FastAPI.
        """
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded image is empty")

        buffer = np.frombuffer(data, dtype=np.uint8)
        try:
            image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted image file",
            ) from exc
        if image is None or image.size == 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid or corrupted image file",
            )

        start = time.perf_counter()
        try:
            pts = _extract_landmarks(image)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        # Không phát hiện thấy bàn tay trong ảnh -> trả về hand_detected=False sạch sẽ.
        if pts is None:
            latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            effective_threshold = (
                active_predictor.default_threshold
                if threshold is None
                else float(threshold)
            )
            return PredictImageResponse(
                hand_detected=False,
                letter=None,
                uncertain=True,
                confidence=0.0,
                threshold=effective_threshold,
                top3=[],
                latency_ms=latency_ms,
            )

        try:
            result = active_predictor.predict_landmarks(pts, threshold=threshold)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        total_latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return PredictImageResponse(
            hand_detected=True,
            letter=result.letter,
            uncertain=result.uncertain,
            confidence=result.confidence,
            threshold=result.threshold,
            top3=result.top3,
            latency_ms=total_latency_ms,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Quản lý vòng đời server: tự đóng tài nguyên MediaPipe C++ khi tắt ứng dụng."""
        nonlocal active_extractor, owns_extractor
        try:
            yield
        finally:
            with extractor_lock:
                if owns_extractor and active_extractor is not None:
                    close_fn = getattr(active_extractor, "close", None)
                    if callable(close_fn):
                        close_fn()
                    active_extractor = None
                    owns_extractor = False

    application = FastAPI(title="VSL Sign Reader API", lifespan=lifespan)
    # Bật CORS để giao diện tách biệt hoặc công cụ kiểm thử bên ngoài đều gọi được API.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Trả về tình trạng server, tên mô hình, danh sách 39 lớp và nhà cung cấp LLM."""
        if predictor is None:
            return HealthResponse(
                status="ok",
                model_loaded=False,
                model_name=None,
                num_classes=0,
                classes=[],
                default_threshold=_DEFAULT_THRESHOLD,
                llm_provider=detect_llm_provider(),
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=predictor.model_name,
            num_classes=len(predictor.classes),
            classes=list(predictor.classes),
            default_threshold=predictor.default_threshold,
            llm_provider=detect_llm_provider(),
        )

    @application.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        """Phân loại 21x3 tọa độ bàn tay gửi từ vòng lặp webcam trên trình duyệt."""
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        try:
            return predictor.predict_landmarks(req.landmarks, threshold=req.threshold)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/predict-image", response_model=PredictImageResponse)
    async def predict_image(
        file: UploadFile = File(...),
        threshold: float | None = Query(
            default=None,
            ge=0.0,
            le=1.0,
            allow_inf_nan=False,
        ),
    ) -> PredictImageResponse:
        """Nhận diện ký hiệu từ ảnh bàn tay tải lên (hoặc từ chế độ dự phòng Server Snapshot).

        Giới hạn kích thước file tối đa 10 MB (trả lỗi 413 nếu vượt quá) trước khi giải mã ảnh.
        """
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        # Chỉ đọc tối đa 10 MB + 1 byte để chặn ngay ảnh quá cỡ mà không ngốn RAM.
        data = await file.read(_MAX_IMAGE_BYTES + 1)
        if len(data) > _MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded image exceeds 10 MB limit",
            )
        return await run_in_threadpool(_run_image_inference, data, threshold, predictor)

    @application.post("/format-text", response_model=FormatTextResponse)
    async def format_text(req: FormatTextRequest) -> FormatTextResponse:
        """Gọi Gemini/Groq khôi phục dấu tiếng Việt cho chuỗi chữ cái thô."""
        return await format_vietnamese_text(req.raw_text)

    @application.get("/")
    def root() -> Any:
        """Phục vụ trang giao diện chính (`static/index.html`) hoặc thông báo JSON nếu chưa có."""
        index_html = resolved_static_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return {
            "status": "ok",
            "docs": "/docs",
            "message": "VSL Sign Reader API is running",
        }

    # Gắn thư mục `/static` để trình duyệt tải CSS, JS và bộ MediaPipe cục bộ.
    if resolved_static_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(resolved_static_dir)),
            name="static",
        )

    return application


# Đối tượng ứng dụng ASGI mặc định được `uvicorn app.main:app` khởi chạy.
app = create_app()
