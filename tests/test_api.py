from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi import FastAPI
from sklearn.ensemble import RandomForestClassifier

from app.main import create_app
from vsl.landmarks import normalize_landmarks
from vsl.modeling import save_model_bundle


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)


def _run_with_app(
    app: FastAPI,
    fn: Callable[[httpx.AsyncClient], Awaitable[None]],
) -> None:
    async def _runner() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                await fn(client)

    asyncio.run(_runner())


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


def _make_png_bytes() -> bytes:
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok is True
    return encoded.tobytes()


def _create_trained_bundle(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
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

    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(np.stack(X_list), np.array(y_list))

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
    mixed_pts = ((pts_a + pts_b + pts_c + pts_d) / 4.0).astype(np.float32)
    return bundle_path, pts_a, mixed_pts


class _StubExtractor:
    def __init__(self, result: np.ndarray | None) -> None:
        self._result = result
        self.close_called = False

    def extract_from_bgr(self, bgr_image: np.ndarray) -> np.ndarray | None:
        assert bgr_image.ndim == 3 and bgr_image.shape[2] == 3
        return self._result

    def close(self) -> None:
        self.close_called = True


def test_missing_model_allows_startup_and_returns_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    app = create_app(
        model_path=tmp_path / "missing.joblib",
        landmarker_path=tmp_path / "missing.task",
        static_dir=tmp_path / "no_static",
    )

    async def _check(client: httpx.AsyncClient) -> None:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "model_loaded": False,
            "model_name": None,
            "num_classes": 0,
            "classes": [],
            "default_threshold": pytest.approx(0.70),
            "llm_provider": "fallback",
        }

        pred = await client.post("/predict", json={"landmarks": _sample_hand_points()})
        assert pred.status_code == 503

        pred_img = await client.post(
            "/predict-image",
            files={"file": ("hand.png", _make_png_bytes(), "image/png")},
        )
        assert pred_img.status_code == 503

        root = await client.get("/")
        assert root.status_code == 200
        assert root.json() == {
            "status": "ok",
            "docs": "/docs",
            "message": "VSL Sign Reader API is running",
        }

        static_resp = await client.get("/static/index.html")
        assert static_resp.status_code == 404

    _run_with_app(app, _check)


def test_health_reports_loaded_model_and_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    bundle_path, _, _ = _create_trained_bundle(tmp_path)

    app = create_app(model_path=bundle_path, static_dir=tmp_path / "no_static")

    async def _check(client: httpx.AsyncClient) -> None:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert data["model_name"] == "random_forest"
        assert data["num_classes"] == 4
        assert data["classes"] == ["A", "B", "C", "D"]
        assert data["default_threshold"] == pytest.approx(0.60)
        assert data["llm_provider"] == "gemini"

    _run_with_app(app, _check)


def test_predict_valid_uncertain_malformed_and_zero_scale(
    tmp_path: Path,
) -> None:
    bundle_path, pts_a, mixed_pts = _create_trained_bundle(tmp_path)
    app = create_app(model_path=bundle_path, static_dir=tmp_path / "no_static")

    async def _check(client: httpx.AsyncClient) -> None:
        valid = await client.post("/predict", json={"landmarks": pts_a.tolist()})
        assert valid.status_code == 200
        valid_data = valid.json()
        assert valid_data["letter"] == "A"
        assert valid_data["uncertain"] is False
        assert valid_data["confidence"] >= 0.60
        assert valid_data["threshold"] == pytest.approx(0.60)
        assert len(valid_data["top3"]) == 3
        assert valid_data["top3"][0]["letter"] == "A"
        assert valid_data["latency_ms"] >= 0.0

        uncertain = await client.post(
            "/predict",
            json={"landmarks": mixed_pts.tolist(), "threshold": 0.95},
        )
        assert uncertain.status_code == 200
        uncertain_data = uncertain.json()
        assert uncertain_data["uncertain"] is True
        assert uncertain_data["letter"] is None
        assert uncertain_data["threshold"] == pytest.approx(0.95)
        assert len(uncertain_data["top3"]) == 3

        wrong_count = await client.post(
            "/predict",
            json={"landmarks": pts_a[:20].tolist()},
        )
        assert wrong_count.status_code == 422

        wrong_dims = await client.post(
            "/predict",
            json={"landmarks": [[0.1, 0.2] for _ in range(21)]},
        )
        assert wrong_dims.status_code == 422

        bad_threshold = await client.post(
            "/predict",
            json={"landmarks": pts_a.tolist(), "threshold": 1.5},
        )
        assert bad_threshold.status_code == 422

        zeros = await client.post(
            "/predict",
            json={"landmarks": [[0.0, 0.0, 0.0] for _ in range(21)]},
        )
        assert zeros.status_code == 422

    _run_with_app(app, _check)


def test_predict_image_error_and_success_modes(tmp_path: Path) -> None:
    bundle_path, pts_a, _ = _create_trained_bundle(tmp_path)
    png_bytes = _make_png_bytes()

    injected_no_hand = _StubExtractor(None)
    app_no_hand = create_app(
        model_path=bundle_path,
        extractor=injected_no_hand,
        static_dir=tmp_path / "no_static",
    )

    async def _check_no_hand(client: httpx.AsyncClient) -> None:
        empty = await client.post(
            "/predict-image",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty.status_code == 400

        corrupt = await client.post(
            "/predict-image",
            files={"file": ("bad.png", b"not-a-valid-image", "image/png")},
        )
        assert corrupt.status_code == 400

        bad_thr = await client.post(
            "/predict-image?threshold=1.5",
            files={"file": ("hand.png", png_bytes, "image/png")},
        )
        assert bad_thr.status_code == 422

        nan_thr = await client.post(
            "/predict-image?threshold=nan",
            files={"file": ("hand.png", png_bytes, "image/png")},
        )
        assert nan_thr.status_code == 422

        no_hand = await client.post(
            "/predict-image?threshold=0.8",
            files={"file": ("hand.png", png_bytes, "image/png")},
        )
        assert no_hand.status_code == 200
        no_hand_data = no_hand.json()
        assert no_hand_data["hand_detected"] is False
        assert no_hand_data["letter"] is None
        assert no_hand_data["uncertain"] is True
        assert no_hand_data["confidence"] == 0.0
        assert no_hand_data["threshold"] == pytest.approx(0.8)
        assert no_hand_data["top3"] == []
        assert no_hand_data["latency_ms"] >= 0.0

    _run_with_app(app_no_hand, _check_no_hand)
    assert injected_no_hand.close_called is False

    app_with_hand = create_app(
        model_path=bundle_path,
        extractor=_StubExtractor(pts_a),
        static_dir=tmp_path / "no_static",
    )

    async def _check_with_hand(client: httpx.AsyncClient) -> None:
        detected = await client.post(
            "/predict-image",
            files={"file": ("hand.png", png_bytes, "image/png")},
        )
        assert detected.status_code == 200
        detected_data = detected.json()
        assert detected_data["hand_detected"] is True
        assert detected_data["letter"] == "A"
        assert detected_data["uncertain"] is False
        assert detected_data["confidence"] >= 0.60
        assert len(detected_data["top3"]) == 3
        assert detected_data["latency_ms"] >= 0.0

    _run_with_app(app_with_hand, _check_with_hand)

    app_degenerate = create_app(
        model_path=bundle_path,
        extractor=_StubExtractor(np.zeros((21, 3), dtype=np.float32)),
        static_dir=tmp_path / "no_static",
    )

    async def _check_degenerate(client: httpx.AsyncClient) -> None:
        deg = await client.post(
            "/predict-image",
            files={"file": ("hand.png", png_bytes, "image/png")},
        )
        assert deg.status_code == 422

    _run_with_app(app_degenerate, _check_degenerate)


def test_predict_image_rejects_oversized_upload_and_cv2_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_path, _, _ = _create_trained_bundle(tmp_path)
    app = create_app(
        model_path=bundle_path,
        extractor=_StubExtractor(None),
        static_dir=tmp_path / "no_static",
    )

    oversized_bytes = b"\x00" * (10 * 1024 * 1024 + 1)
    png_bytes = _make_png_bytes()

    async def _check_oversized(client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/predict-image",
            files={"file": ("huge.png", oversized_bytes, "image/png")},
        )
        assert resp.status_code == 413
        assert "10 MB" in resp.json()["detail"]

    _run_with_app(app, _check_oversized)

    def _raise_cv2_error(buf: np.ndarray, flags: int) -> np.ndarray | None:
        raise cv2.error("simulated decode error")

    monkeypatch.setattr("app.main.cv2.imdecode", _raise_cv2_error)

    async def _check_cv2_error(client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/predict-image",
            files={"file": ("corrupt.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "Invalid or corrupted image file"

    _run_with_app(app, _check_cv2_error)


def test_predict_image_serializes_extractor_access(tmp_path: Path) -> None:
    bundle_path, pts_a, _ = _create_trained_bundle(tmp_path)
    png_bytes = _make_png_bytes()
    guard = threading.Lock()
    state = {"active": 0, "max_active": 0}

    class _ConcurrencyCheckingExtractor:
        def extract_from_bgr(self, bgr_image: np.ndarray) -> np.ndarray | None:
            with guard:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            try:
                time.sleep(0.02)
                return pts_a
            finally:
                with guard:
                    state["active"] -= 1

    app = create_app(
        model_path=bundle_path,
        extractor=_ConcurrencyCheckingExtractor(),
        static_dir=tmp_path / "no_static",
    )

    async def _check(client: httpx.AsyncClient) -> None:
        responses = await asyncio.gather(
            client.post(
                "/predict-image",
                files={"file": ("h1.png", png_bytes, "image/png")},
            ),
            client.post(
                "/predict-image",
                files={"file": ("h2.png", png_bytes, "image/png")},
            ),
        )
        assert [r.status_code for r in responses] == [200, 200]
        assert state["max_active"] == 1

    _run_with_app(app, _check)


def test_predict_image_missing_landmarker_returns_503(tmp_path: Path) -> None:
    bundle_path, _, _ = _create_trained_bundle(tmp_path)
    app = create_app(
        model_path=bundle_path,
        landmarker_path=tmp_path / "missing.task",
        static_dir=tmp_path / "no_static",
    )

    async def _check(client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/predict-image",
            files={"file": ("hand.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 503

    _run_with_app(app, _check)


def test_predict_image_lazy_extractor_closed_on_lifespan_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_path, pts_a, _ = _create_trained_bundle(tmp_path)
    fake_task = tmp_path / "hand_landmarker.task"
    fake_task.write_bytes(b"fake-task")

    events: list[str] = []

    class _FakeExtractor:
        def __init__(self, model_path: Path) -> None:
            events.append(f"init:{Path(model_path).name}")

        def extract_from_bgr(self, bgr_image: np.ndarray) -> np.ndarray | None:
            events.append("extract")
            return pts_a

        def close(self) -> None:
            events.append("close")

    monkeypatch.setattr("app.main.HandWorldExtractor", _FakeExtractor)

    app = create_app(
        model_path=bundle_path,
        landmarker_path=fake_task,
        static_dir=tmp_path / "no_static",
    )

    async def _check(client: httpx.AsyncClient) -> None:
        resp = await client.post(
            "/predict-image",
            files={"file": ("hand.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 200
        assert resp.json()["letter"] == "A"
        assert "close" not in events

    _run_with_app(app, _check)
    assert events == ["init:hand_landmarker.task", "extract", "close"]


def test_format_text_fallback_without_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    app = create_app(
        model_path=tmp_path / "missing.joblib",
        static_dir=tmp_path / "no_static",
    )

    async def _check(client: httpx.AsyncClient) -> None:
        resp = await client.post("/format-text", json={"raw_text": "  XIN CHAO  "})
        assert resp.status_code == 200
        data = resp.json()
        assert data["raw_text"] == "  XIN CHAO  "
        assert data["formatted_text"] == "XIN CHAO"
        assert data["used_llm"] is False
        assert data["provider"] == "fallback"
        assert data["note"] is not None

    _run_with_app(app, _check)


def test_root_serves_index_html_and_mounts_static_when_present(
    tmp_path: Path,
) -> None:
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    index_html = "<!doctype html><html><body>VSL Ready</body></html>"
    (static_dir / "index.html").write_text(index_html, encoding="utf-8")
    (static_dir / "hello.txt").write_text("static-ok", encoding="utf-8")

    app = create_app(
        model_path=tmp_path / "missing.joblib",
        static_dir=static_dir,
    )

    async def _check(client: httpx.AsyncClient) -> None:
        root = await client.get("/")
        assert root.status_code == 200
        assert "VSL Ready" in root.text

        asset = await client.get("/static/hello.txt")
        assert asset.status_code == 200
        assert asset.text == "static-ok"

    _run_with_app(app, _check)


def test_cors_headers_allow_all_origins(tmp_path: Path) -> None:
    app = create_app(
        model_path=tmp_path / "missing.joblib",
        static_dir=tmp_path / "no_static",
    )

    async def _check(client: httpx.AsyncClient) -> None:
        resp = await client.get("/health", headers={"Origin": "http://localhost:3000"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "*"

        preflight = await client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "*"

    _run_with_app(app, _check)


def test_create_app_uses_env_var_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    bundle_path, _, _ = _create_trained_bundle(tmp_path)
    monkeypatch.setenv("VSL_MODEL_PATH", str(bundle_path))
    monkeypatch.setenv("HAND_LANDMARKER_PATH", str(tmp_path / "missing.task"))

    app = create_app(static_dir=tmp_path / "no_static")

    async def _check(client: httpx.AsyncClient) -> None:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert health.json()["num_classes"] == 4

    _run_with_app(app, _check)
