from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.ensemble import RandomForestClassifier

from app.predictor import VSLPredictor
from app.schemas import (
    FormatTextRequest,
    FormatTextResponse,
    HealthResponse,
    PredictImageResponse,
    PredictRequest,
    PredictResponse,
    TopPrediction,
)
from vsl.landmarks import normalize_landmarks
from vsl.modeling import FEATURE_VERSION, save_model_bundle


def _sample_hand_points(offset_x: float = 0.0, scale: float = 0.05) -> list[list[float]]:
    pts = []
    for idx in range(21):
        pts.append(
            [
                float(idx) * scale + offset_x,
                float((idx % 5) - 2) * scale * 0.5,
                float(idx % 3) * scale * 0.25,
            ]
        )
    return pts


def test_predict_request_accepts_valid_landmarks_and_threshold() -> None:
    req = PredictRequest(landmarks=_sample_hand_points(), threshold=0.75)
    assert len(req.landmarks) == 21
    assert req.threshold == 0.75

    req_default = PredictRequest(landmarks=_sample_hand_points())
    assert req_default.threshold is None


@pytest.mark.parametrize(
    "bad_landmarks",
    [
        [],
        _sample_hand_points()[:20],
        _sample_hand_points() + [[0.1, 0.2, 0.3]],
        [[0.1, 0.2] for _ in range(21)],
        [[0.1, 0.2, 0.3, 0.4] for _ in range(21)],
    ],
)
def test_predict_request_rejects_invalid_shape(bad_landmarks: list[list[float]]) -> None:
    with pytest.raises(ValidationError):
        PredictRequest(landmarks=bad_landmarks)


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_predict_request_rejects_non_finite_coordinates_and_threshold(bad_val: float) -> None:
    pts = _sample_hand_points()
    pts[5][1] = bad_val
    with pytest.raises(ValidationError):
        PredictRequest(landmarks=pts)

    with pytest.raises(ValidationError):
        PredictRequest(landmarks=_sample_hand_points(), threshold=bad_val)


@pytest.mark.parametrize("bad_threshold", [-0.01, 1.01])
def test_predict_request_rejects_out_of_range_threshold(bad_threshold: float) -> None:
    with pytest.raises(ValidationError):
        PredictRequest(landmarks=_sample_hand_points(), threshold=bad_threshold)


def test_predictor_load_missing_file_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError):
        VSLPredictor.load(missing)


def test_predictor_load_invalid_bundle_raises(tmp_path: Path) -> None:
    bad_bundle_path = tmp_path / "bad.joblib"
    joblib.dump({"classes": ["A", "B"]}, bad_bundle_path)
    with pytest.raises(ValueError):
        VSLPredictor.load(bad_bundle_path)


def test_predictor_load_and_predict_confident_and_uncertain(tmp_path: Path) -> None:
    pts_a = np.array(_sample_hand_points(offset_x=0.0, scale=0.05), dtype=np.float32)
    pts_b = np.array(_sample_hand_points(offset_x=0.0, scale=0.05), dtype=np.float32)
    pts_b[1:, 1] += 0.35
    pts_c = np.array(_sample_hand_points(offset_x=0.0, scale=0.05), dtype=np.float32)
    pts_c[1:, 2] -= 0.35
    pts_d = np.array(_sample_hand_points(offset_x=0.0, scale=0.05), dtype=np.float32)
    pts_d[1:, 0] -= 0.45

    X_list, y_list = [], []
    rng = np.random.default_rng(42)
    for label, base in [("A", pts_a), ("B", pts_b), ("C", pts_c), ("D", pts_d)]:
        for _ in range(15):
            noisy = base + rng.normal(0.0, 0.002, size=base.shape).astype(np.float32)
            X_list.append(normalize_landmarks(noisy))
            y_list.append(label)

    X = np.stack(X_list)
    y = np.array(y_list)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)

    bundle_path = tmp_path / "vsl_model.joblib"
    labels_path = tmp_path / "labels.json"
    save_model_bundle(
        bundle_path=bundle_path,
        labels_path=labels_path,
        model=clf,
        classes=["A", "B", "C", "D"],
        model_name="random_forest",
        default_threshold=0.60,
        cv_macro_f1=0.98,
    )

    predictor = VSLPredictor.load(bundle_path)
    assert predictor.classes == ["A", "B", "C", "D"]
    assert predictor.model_name == "random_forest"
    assert predictor.default_threshold == pytest.approx(0.60)
    assert predictor.feature_version == FEATURE_VERSION

    confident = predictor.predict_landmarks(pts_a.tolist())
    assert isinstance(confident, PredictResponse)
    assert confident.uncertain is False
    assert confident.letter == "A"
    assert confident.threshold == pytest.approx(0.60)
    assert confident.confidence >= 0.60
    assert confident.latency_ms >= 0.0
    assert len(confident.top3) == 3
    assert confident.top3[0].letter == "A"
    confidences = [item.confidence for item in confident.top3]
    assert confidences == sorted(confidences, reverse=True)

    mixed_pts = ((pts_a + pts_b + pts_c + pts_d) / 4.0).tolist()
    uncertain = predictor.predict_landmarks(mixed_pts, threshold=0.95)
    assert uncertain.uncertain is True
    assert uncertain.letter is None
    assert uncertain.threshold == pytest.approx(0.95)
    assert len(uncertain.top3) == 3


class _ReorderedModel:
    classes_ = np.array(["D", "B", "A", "C"])

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        assert features.shape == (1, 63)
        # Probabilities correspond to ["D", "B", "A", "C"]
        return np.array([[0.10, 0.25, 0.60, 0.05]], dtype=np.float64)


def test_predictor_aligns_probabilities_to_model_classes_order() -> None:
    predictor = VSLPredictor(
        model=_ReorderedModel(),
        classes=["A", "B", "C", "D"],
        model_name="mock_reordered",
        default_threshold=0.50,
        feature_version=FEATURE_VERSION,
    )
    res = predictor.predict_landmarks(_sample_hand_points())
    assert res.uncertain is False
    assert res.letter == "A"
    assert res.confidence == pytest.approx(0.60)
    assert [p.letter for p in res.top3] == ["A", "B", "D"]
    assert [p.confidence for p in res.top3] == pytest.approx([0.60, 0.25, 0.10])

    # Boundary check: exact threshold -> confident; strictly above -> uncertain
    at_boundary = predictor.predict_landmarks(_sample_hand_points(), threshold=0.60)
    assert at_boundary.uncertain is False
    assert at_boundary.letter == "A"

    above_boundary = predictor.predict_landmarks(_sample_hand_points(), threshold=0.61)
    assert above_boundary.uncertain is True
    assert above_boundary.letter is None
    assert [p.letter for p in above_boundary.top3] == ["A", "B", "D"]


def test_predictor_rejects_bad_threshold_and_degenerate_landmarks() -> None:
    predictor = VSLPredictor(
        model=_ReorderedModel(),
        classes=["A", "B", "C", "D"],
        model_name="mock_reordered",
        default_threshold=0.50,
        feature_version=FEATURE_VERSION,
    )
    with pytest.raises(ValueError):
        predictor.predict_landmarks(_sample_hand_points(), threshold=1.2)
    with pytest.raises(ValueError):
        predictor.predict_landmarks([[0.0, 0.0, 0.0] for _ in range(21)])


def test_schemas_construct_cleanly() -> None:
    top = TopPrediction(letter="A", confidence=0.9)
    img_resp = PredictImageResponse(
        hand_detected=True,
        letter="A",
        uncertain=False,
        confidence=0.9,
        threshold=0.7,
        top3=[top],
        latency_ms=1.5,
    )
    assert img_resp.hand_detected is True

    fmt_req = FormatTextRequest(raw_text="XIN CHAO")
    fmt_resp = FormatTextResponse(
        raw_text=fmt_req.raw_text,
        formatted_text="Xin chào",
        used_llm=True,
        provider="gemini",
        note=None,
    )
    assert fmt_resp.provider == "gemini"

    health = HealthResponse(
        status="ok",
        model_loaded=True,
        model_name="random_forest",
        num_classes=4,
        classes=["A", "B", "C", "D"],
        default_threshold=0.7,
        llm_provider="fallback",
    )
    assert health.model_loaded is True
