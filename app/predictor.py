"""Production model bundle loader and landmark inference wrapper.

Big picture:
    When the FastAPI server starts, it loads `models/vsl_model.joblib` once into
    a `VSLPredictor` object. Every time the browser sends 21x3 hand landmarks to
    `POST /predict`, `VSLPredictor.predict_landmarks()` normalizes them using the
    exact same math used during training, asks the MLP classifier for probabilities
    over all 39 classes, checks the confidence threshold, and returns the top-3 result.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np

# Make `src/vsl` importable when running the backend directly.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app.schemas import PredictResponse, TopPrediction
from vsl.landmarks import normalize_landmarks


def _validate_threshold(value: float) -> float:
    """Verify a confidence threshold is a real number in [0.0, 1.0]."""
    thr = float(value)
    if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
        raise ValueError(f"threshold must be finite and in [0.0, 1.0], got {value}")
    return thr


class VSLPredictor:
    """Holds the loaded scikit-learn classifier and runs single-hand inference."""

    def __init__(
        self,
        model: Any,
        classes: Sequence[str],
        model_name: str,
        default_threshold: float = 0.70,
        feature_version: str = "world_wrist_l2_v1",
    ) -> None:
        """Initialize the predictor with a fitted scikit-learn model and metadata.

        Args:
            model: Fitted classifier supporting `predict_proba(X)`.
            classes: Ordered list of class labels (e.g. 39 VSL letters/digits).
            model_name: Short name of the winning architecture (e.g. `"mlp"`).
            default_threshold: Default confidence cutoff tuned from CV.
            feature_version: Tag recording which landmark normalization was used.
        """
        if not hasattr(model, "predict_proba"):
            raise ValueError("Loaded model must implement predict_proba()")
        if isinstance(classes, (str, bytes)):
            raise ValueError("classes must be a sequence of class labels, not str/bytes")
        class_list = [str(c) for c in classes]
        if not class_list:
            raise ValueError("classes must be a non-empty sequence")

        self.model = model
        self.classes: list[str] = class_list
        self.model_name: str = str(model_name)
        self.default_threshold: float = _validate_threshold(default_threshold)
        self.feature_version: str = str(feature_version)

    @classmethod
    def load(cls, model_path: Path) -> VSLPredictor:
        """Load a saved `.joblib` model bundle from disk and wrap it in `VSLPredictor`.

        Args:
            model_path: Path to `models/vsl_model.joblib` created by `scripts/train.py`.

        Returns:
            Ready-to-use `VSLPredictor` instance.
        """
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model bundle not found: {path}")

        bundle = joblib.load(path)
        if not isinstance(bundle, Mapping):
            raise ValueError(
                f"Expected model bundle mapping in {path}, got {type(bundle).__name__}"
            )
        if "model" not in bundle or "classes" not in bundle:
            raise ValueError(
                f"Model bundle {path} must contain 'model' and 'classes' keys"
            )

        model = bundle["model"]
        classes = [str(c) for c in bundle["classes"]]
        model_name = str(bundle.get("model_name", type(model).__name__))
        default_threshold = float(bundle.get("default_threshold", 0.70))
        feature_version = str(bundle.get("feature_version", "unknown"))

        return cls(
            model=model,
            classes=classes,
            model_name=model_name,
            default_threshold=default_threshold,
            feature_version=feature_version,
        )

    def predict_landmarks(
        self,
        landmarks: Sequence[Sequence[float]],
        threshold: float | None = None,
    ) -> PredictResponse:
        """Predict the VSL sign from one hand's 21x3 world landmarks.

        Step-by-step:
            1. Pick `threshold` (user slider override if given, else `default_threshold`).
            2. Normalize the 21x3 landmarks (wrist origin + L2 scale -> 63 numbers).
            3. Run `model.predict_proba()` to get a probability for every class.
            4. Sort all classes from highest probability to lowest and keep the top 3.
            5. If `top_conf < effective_threshold`, mark `uncertain=True` and set
               `letter=None` so the app avoids typing low-confidence guesses.

        Args:
            landmarks: 21x3 hand world coordinates in meters.
            threshold: Optional override for the confidence cutoff in [0.0, 1.0].

        Returns:
            `PredictResponse` containing predicted letter, confidence, top-3, and latency.
        """
        effective_threshold = (
            self.default_threshold
            if threshold is None
            else _validate_threshold(threshold)
        )

        start = time.perf_counter()
        # Reshape (63,) -> (1, 63) because scikit-learn expects a 2D batch of rows.
        features = normalize_landmarks(landmarks).reshape(1, -1)
        probs_batch = np.asarray(self.model.predict_proba(features), dtype=np.float64)
        if probs_batch.ndim != 2 or probs_batch.shape[0] < 1:
            raise ValueError(
                f"Unexpected predict_proba output shape: {probs_batch.shape}"
            )
        probs = probs_batch[0]

        model_classes = (
            [str(c) for c in self.model.classes_]
            if hasattr(self.model, "classes_")
            else list(self.classes)
        )
        if len(model_classes) != len(probs):
            raise ValueError(
                f"Class count ({len(model_classes)}) does not match probabilities ({len(probs)})"
            )

        # Pair each class name with its predicted probability.
        scores_by_class: dict[str, float] = {cls_name: 0.0 for cls_name in self.classes}
        for cls_name, prob in zip(model_classes, probs, strict=True):
            scores_by_class[cls_name] = float(prob)

        # Rank classes by highest probability first (alphabetical tie-breaker).
        ranked = sorted(
            scores_by_class.items(),
            key=lambda item: (-item[1], item[0]),
        )
        top3 = [
            TopPrediction(letter=lbl, confidence=float(conf))
            for lbl, conf in ranked[:3]
        ]
        top_letter, top_conf = ranked[0]
        latency_ms = max(0.0, (time.perf_counter() - start) * 1000.0)

        # Uncertainty gate: hide the letter when the model is not confident enough.
        uncertain = top_conf < effective_threshold
        return PredictResponse(
            letter=None if uncertain else top_letter,
            uncertain=uncertain,
            confidence=float(top_conf),
            threshold=float(effective_threshold),
            top3=top3,
            latency_ms=float(latency_ms),
        )
