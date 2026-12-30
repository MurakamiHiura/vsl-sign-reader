"""Pydantic request and response schemas for the VSL FastAPI backend.

Big picture:
    FastAPI uses Pydantic `BaseModel` classes to automatically:
      1. Validate every incoming JSON request (returning HTTP 422 if anything
         is missing, wrong type, NaN/Inf, or out of range).
      2. Guarantee every API response has a consistent JSON structure.
      3. Auto-generate the interactive API documentation page at `/docs`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Allow importing `vsl.*` from `src/` when running `uvicorn app.main:app` directly.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.landmarks import NUM_LANDMARKS


class TopPrediction(BaseModel):
    """One ranked class candidate inside the top-3 prediction list.

    Example JSON: `{"letter": "B", "confidence": 0.96}`
    """

    letter: str
    confidence: float


class PredictRequest(BaseModel):
    """JSON body accepted by `POST /predict`.

    Fields:
        landmarks: Exactly 21 hand joints, each as `[x, y, z]` in meters
            (comes from MediaPipe `worldLandmarks` running in the browser).
        threshold: Optional confidence cutoff between 0.0 and 1.0. If omitted,
            the server uses the model's `default_threshold`.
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
        """Reject any payload that isn't exactly 21 finite 3D points."""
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
    """JSON response returned by `POST /predict`.

    Fields:
        letter: Recognized sign (e.g. `"B"`) if confident, or `null` if uncertain.
        uncertain: `True` when `confidence < threshold` (triggers "?" in the UI).
        confidence: Highest class probability (0.0 to 1.0).
        threshold: The confidence cutoff actually applied for this request.
        top3: The 3 most likely letters and their probabilities.
        latency_ms: How long inference took on the server, in milliseconds.
    """

    letter: str | None
    uncertain: bool
    confidence: float
    threshold: float
    top3: list[TopPrediction]
    latency_ms: float


class PredictImageResponse(PredictResponse):
    """JSON response returned by `POST /predict-image`.

    Inherits all fields of `PredictResponse` and adds `hand_detected` so the UI
    can distinguish "no hand found in photo" from "hand found but uncertain".
    """

    hand_detected: bool


class FormatTextRequest(BaseModel):
    """JSON body accepted by `POST /format-text` (raw unaccented text)."""

    raw_text: str


class FormatTextResponse(BaseModel):
    """JSON response returned by `POST /format-text`.

    Fields:
        raw_text: Original unaccented input (e.g. `"XIN CHAO TOI TEN MINH"`).
        formatted_text: Restored Vietnamese text (e.g. `"Xin chào, tôi tên Minh."`),
            or cleaned raw text if LLM was unavailable.
        used_llm: `True` if Gemini or Groq succeeded; `False` if fallback was used.
        provider: Which service answered (`"gemini"`, `"groq"`, or `"fallback"`).
        note: Short diagnostic note shown in the UI when fallback is triggered.
    """

    raw_text: str
    formatted_text: str
    used_llm: bool
    provider: Literal["gemini", "groq", "fallback"]
    note: str | None = None


class HealthResponse(BaseModel):
    """JSON response returned by `GET /health` to populate top status badges."""

    # Allow field names starting with `model_` without triggering Pydantic warnings.
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_name: str | None
    num_classes: int
    classes: list[str]
    default_threshold: float
    llm_provider: Literal["gemini", "groq", "fallback"]
