"""Decoupled FastAPI backend for the VSL Live Fingerspelling Reader."""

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

_DEFAULT_MODEL_PATH = "models/vsl_model.joblib"
_DEFAULT_LANDMARKER_PATH = "static/models/hand_landmarker.task"
_DEFAULT_STATIC_DIR = "static"
_DEFAULT_THRESHOLD = 0.70
_MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _resolve_env_path(env_name: str, default_value: str) -> Path:
    raw = os.getenv(env_name, "").strip()
    return Path(raw) if raw else Path(default_value)


def create_app(
    model_path: Path | None = None,
    landmarker_path: Path | None = None,
    extractor: Any | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the VSL FastAPI application."""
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

    extractor_lock = threading.Lock()
    active_extractor: Any | None = extractor
    owns_extractor = False

    def _extract_landmarks(bgr_image: np.ndarray) -> np.ndarray | None:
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
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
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
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")
        data = await file.read(_MAX_IMAGE_BYTES + 1)
        if len(data) > _MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded image exceeds 10 MB limit",
            )
        return await run_in_threadpool(_run_image_inference, data, threshold, predictor)

    @application.post("/format-text", response_model=FormatTextResponse)
    async def format_text(req: FormatTextRequest) -> FormatTextResponse:
        return await format_vietnamese_text(req.raw_text)

    @application.get("/")
    def root() -> Any:
        index_html = resolved_static_dir / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
        return {
            "status": "ok",
            "docs": "/docs",
            "message": "VSL Sign Reader API is running",
        }

    if resolved_static_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(resolved_static_dir)),
            name="static",
        )

    return application


app = create_app()
