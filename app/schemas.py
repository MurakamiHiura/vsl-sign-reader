"""Pydantic request and response schemas for the VSL FastAPI backend."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.landmarks import NUM_LANDMARKS


class TopPrediction(BaseModel):
    """Single candidate prediction with class label and probability."""

    letter: str
    confidence: float


class PredictRequest(BaseModel):
    """Request payload carrying 21x3 MediaPipe hand_world_landmarks in meters."""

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
        """Ensure exactly 21 landmarks, each with 3 finite coordinates."""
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
    """Inference output from VSLPredictor including uncertainty gate and top-3."""

    letter: str | None
    uncertain: bool
    confidence: float
    threshold: float
    top3: list[TopPrediction]
    latency_ms: float


class PredictImageResponse(PredictResponse):
    """Inference output for uploaded hand image endpoint."""

    hand_detected: bool


class FormatTextRequest(BaseModel):
    """Raw fingerspelled string submitted for Vietnamese diacritic restoration."""

    raw_text: str


class FormatTextResponse(BaseModel):
    """Formatted Vietnamese text with LLM provider status and fallback note."""

    raw_text: str
    formatted_text: str
    used_llm: bool
    provider: Literal["gemini", "groq", "fallback"]
    note: str | None = None


class HealthResponse(BaseModel):
    """Backend health and loaded model metadata."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_name: str | None
    num_classes: int
    classes: list[str]
    default_threshold: float
    llm_provider: Literal["gemini", "groq", "fallback"]
