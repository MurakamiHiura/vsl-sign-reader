from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vsl.dataset import (
    LANDMARK_COLUMNS,
    LabeledSample,
    discover_samples,
    landmarks_to_row,
    load_landmarks_csv,
    save_landmarks_csv,
)
from vsl.mediapipe_extractor import HandWorldExtractor

MODEL_PATH = Path(__file__).resolve().parent.parent / "static" / "models" / "hand_landmarker.task"


def test_discover_samples_folder_layout(tmp_path: Path):
    for label in ["a", "B"]:
        d = tmp_path / label
        d.mkdir()
        (d / f"{label}_01_jpg.rf.abc123.jpg").write_bytes(b"fake")
    samples = discover_samples(tmp_path)
    assert all(isinstance(s, LabeledSample) for s in samples)
    assert {s.label for s in samples} == {"A", "B"}
    assert all(s.bbox_norm is None for s in samples)
    assert {s.source_id for s in samples} == {"a_01", "B_01"}


def test_discover_samples_folder_layout_allowed_labels_and_extensions(tmp_path: Path):
    for label, ext in [("a", "jpg"), ("b", "png"), ("c", "webp"), ("noise", "txt")]:
        d = tmp_path / label
        d.mkdir()
        (d / f"sample_{label}.{ext}").write_bytes(b"fake")

    samples = discover_samples(tmp_path, allowed_labels={"a", "C"})
    assert {s.label for s in samples} == {"A", "C"}
    assert len(samples) == 2


def test_discover_samples_yolo_layout(tmp_path: Path):
    (tmp_path / "data.yaml").write_text("names: ['A', 'B']\n", encoding="utf-8")
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "labels").mkdir(parents=True)
    (tmp_path / "train" / "images" / "img1.rf.xyz.jpg").write_bytes(b"fake")
    (tmp_path / "train" / "labels" / "img1.rf.xyz.txt").write_text(
        "1 0.5 0.5 0.4 0.6\n", encoding="utf-8"
    )
    samples = discover_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].label == "B"
    assert samples[0].source_id == "img1"
    assert samples[0].bbox_norm == (0.5, 0.5, 0.4, 0.6)


def test_discover_samples_yolo_dict_names_splits_and_allowed_labels(tmp_path: Path):
    (tmp_path / "data.yaml").write_text(
        "names:\n  0: ' a '\n  1: 'b'\n  2: 'Đ'\n",
        encoding="utf-8",
    )
    for split, img_name, cls_id in [
        ("valid", "v1_jpg.rf.111.jpg", 0),
        ("val", "v2.png", 1),
        ("test", "t1.jpeg", 2),
    ]:
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir(parents=True)
        (tmp_path / split / "images" / img_name).write_bytes(b"fake")
        stem = Path(img_name).stem
        (tmp_path / split / "labels" / f"{stem}.txt").write_text(
            f"{cls_id} 0.4 0.5 0.2 0.3\n", encoding="utf-8"
        )

    all_samples = discover_samples(tmp_path)
    assert {s.label for s in all_samples} == {"A", "B", "Đ"}
    assert {s.source_id for s in all_samples} == {"v1", "v2", "t1"}

    filtered = discover_samples(tmp_path, allowed_labels={"a", "đ"})
    assert {s.label for s in filtered} == {"A", "Đ"}
    assert len(filtered) == 2


def test_discover_samples_yolo_direct_images_dir(tmp_path: Path):
    (tmp_path / "data.yaml").write_text("names: {0: 'C'}\n", encoding="utf-8")
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "images" / "direct_01.jpg").write_bytes(b"fake")
    (tmp_path / "labels" / "direct_01.txt").write_text(
        "0 0.5 0.5 0.3 0.3\n", encoding="utf-8"
    )
    samples = discover_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].label == "C"
    assert samples[0].source_id == "direct_01"


def test_landmarks_csv_columns_and_roundtrip(tmp_path: Path):
    assert len(LANDMARK_COLUMNS) == 63
    assert LANDMARK_COLUMNS[:3] == ["x0", "y0", "z0"]
    assert LANDMARK_COLUMNS[-3:] == ["x20", "y20", "z20"]

    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    row = {"label": "A", "source_id": "src1"}
    for i in range(21):
        row[f"x{i}"], row[f"y{i}"], row[f"z{i}"] = map(float, pts[i])
    csv_path = tmp_path / "nested" / "landmarks.csv"
    save_landmarks_csv([row], csv_path)
    loaded_pts, labels, src_ids = load_landmarks_csv(csv_path)
    assert loaded_pts.shape == (1, 21, 3)
    assert loaded_pts.dtype == np.float32
    assert labels.dtype.kind in {"U", "S"}
    assert src_ids.dtype.kind in {"U", "S"}
    assert list(labels) == ["A"]
    assert list(src_ids) == ["src1"]
    np.testing.assert_allclose(loaded_pts[0], pts, atol=1e-6)


def test_landmarks_csv_empty_roundtrip(tmp_path: Path):
    csv_path = tmp_path / "empty.csv"
    save_landmarks_csv([], csv_path)
    loaded_pts, labels, src_ids = load_landmarks_csv(csv_path)
    assert loaded_pts.shape == (0, 21, 3)
    assert loaded_pts.dtype == np.float32
    assert len(labels) == 0
    assert len(src_ids) == 0


def test_hand_world_extractor_returns_none_on_blank_image():
    if not MODEL_PATH.is_file():
        pytest.skip(f"Missing MediaPipe task model at {MODEL_PATH}")

    blank = np.zeros((128, 128, 3), dtype=np.uint8)
    with HandWorldExtractor(MODEL_PATH) as extractor:
        result = extractor.extract_from_bgr(blank)
    assert result is None


def test_hand_world_extractor_raises_when_model_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        HandWorldExtractor(tmp_path / "missing.task")


def test_hand_world_extractor_parses_mock_landmarks(monkeypatch, tmp_path: Path):
    dummy_model = tmp_path / "dummy.task"
    dummy_model.write_bytes(b"dummy")

    fake_lms = [
        SimpleNamespace(x=float(i) * 0.01, y=float(i) * 0.02, z=float(i) * -0.01)
        for i in range(21)
    ]

    class FakeLandmarker:
        def __init__(self):
            self.closed = False

        def detect(self, mp_image):
            return SimpleNamespace(hand_world_landmarks=[fake_lms])

        def close(self):
            self.closed = True

    fake_instance = FakeLandmarker()
    monkeypatch.setattr(
        "vsl.mediapipe_extractor.vision.HandLandmarker.create_from_options",
        lambda options: fake_instance,
    )

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    with HandWorldExtractor(dummy_model) as extractor:
        pts = extractor.extract_from_bgr(img)
    assert fake_instance.closed is True
    assert pts is not None
    assert pts.shape == (21, 3)
    assert pts.dtype == np.float32
    np.testing.assert_allclose(pts[5], [0.05, 0.10, -0.05], atol=1e-6)


def test_audit_dataset_and_extract_scripts_end_to_end(tmp_path: Path):
    import cv2

    from scripts.audit_dataset import audit_dataset
    from scripts.extract_landmarks import extract_dataset_landmarks

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "data.yaml").write_text("names: {0: 'A', 1: 'Đ'}\n", encoding="utf-8")
    (raw_dir / "train" / "images").mkdir(parents=True)
    (raw_dir / "train" / "labels").mkdir(parents=True)

    blank = np.full((96, 96, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", blank)
    assert ok

    for idx, (stem, cls_id) in enumerate([("mẫu_01", 0), ("sample_02", 1)]):
        (raw_dir / "train" / "images" / f"{stem}.png").write_bytes(buf.tobytes())
        (raw_dir / "train" / "labels" / f"{stem}.txt").write_text(
            f"{cls_id} 0.5 0.5 0.6 0.6\n", encoding="utf-8"
        )

    out_grid = tmp_path / "reports" / "pose_reference.png"
    counts = audit_dataset(raw_dir=raw_dir, out_grid=out_grid, min_samples_warn=2)
    assert counts == {"A": 1, "Đ": 1}
    assert out_grid.is_file() and out_grid.stat().st_size > 0

    if not MODEL_PATH.is_file():
        pytest.skip(f"Missing MediaPipe task model at {MODEL_PATH}")

    out_csv = tmp_path / "processed" / "train_landmarks.csv"
    detected, total = extract_dataset_landmarks(
        raw_dir=raw_dir,
        out_csv=out_csv,
        model_path=MODEL_PATH,
    )
    assert total == 2
    assert detected == 0
    assert out_csv.is_file()
    pts, labels, src_ids = load_landmarks_csv(out_csv)
    assert pts.shape == (0, 21, 3)
    assert len(labels) == 0
    assert len(src_ids) == 0


def test_landmarks_to_row_roundtrip_and_shape_validation(tmp_path: Path):
    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.005
    row = landmarks_to_row("Đ", "src_vn_01", pts)
    assert row["label"] == "Đ"
    assert row["source_id"] == "src_vn_01"
    assert len(row) == 2 + 63

    csv_path = tmp_path / "from_helper.csv"
    save_landmarks_csv([row], csv_path)
    loaded_pts, labels, src_ids = load_landmarks_csv(csv_path)
    assert loaded_pts.shape == (1, 21, 3)
    assert list(labels) == ["Đ"]
    assert list(src_ids) == ["src_vn_01"]
    np.testing.assert_allclose(loaded_pts[0], pts, atol=1e-6)

    with pytest.raises(ValueError):
        landmarks_to_row("A", "src", np.zeros((20, 3), dtype=np.float32))


def test_extract_dataset_landmarks_positive_detection(monkeypatch, tmp_path: Path):
    import cv2

    from scripts.extract_landmarks import extract_dataset_landmarks

    dummy_model = tmp_path / "dummy.task"
    dummy_model.write_bytes(b"dummy")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "data.yaml").write_text("names: ['A', 'Đ']\n", encoding="utf-8")
    (raw_dir / "train" / "images").mkdir(parents=True)
    (raw_dir / "train" / "labels").mkdir(parents=True)

    img = np.full((80, 100, 3), 150, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    for stem, cls_id in [("mẫu_01.rf.aaa111", 0), ("sample_02.rf.bbb222", 1)]:
        (raw_dir / "train" / "images" / f"{stem}.png").write_bytes(buf.tobytes())
        (raw_dir / "train" / "labels" / f"{stem}.txt").write_text(
            f"{cls_id} 0.5 0.5 0.4 0.5\n", encoding="utf-8"
        )

    expected_pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.002
    fake_lms = [
        SimpleNamespace(x=float(x), y=float(y), z=float(z))
        for x, y, z in expected_pts
    ]

    class FakeLandmarker:
        def __init__(self):
            self.calls = 0

        def detect(self, mp_image):
            self.calls += 1
            # First sample succeeds, second sample simulates missed detection.
            if self.calls == 1:
                return SimpleNamespace(hand_world_landmarks=[fake_lms])
            return SimpleNamespace(hand_world_landmarks=[])

        def close(self):
            pass

    monkeypatch.setattr(
        "vsl.mediapipe_extractor.vision.HandLandmarker.create_from_options",
        lambda options: FakeLandmarker(),
    )

    out_csv = tmp_path / "processed" / "train_landmarks.csv"
    detected, total = extract_dataset_landmarks(
        raw_dir=raw_dir,
        out_csv=out_csv,
        model_path=dummy_model,
    )
    assert total == 2
    assert detected == 1
    assert out_csv.is_file()

    loaded_pts, labels, src_ids = load_landmarks_csv(out_csv)
    assert loaded_pts.shape == (1, 21, 3)
    assert loaded_pts.dtype == np.float32
    assert list(labels) == ["A"]
    assert list(src_ids) == ["mẫu_01"]
    np.testing.assert_allclose(loaded_pts[0], expected_pts, atol=1e-6)


