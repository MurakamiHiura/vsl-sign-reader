"""Tests for scripts/collect_landmarks.py and scripts/evaluate.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from scripts.collect_landmarks import DEFAULT_VSL_LABELS, resolve_labels
from scripts.evaluate import evaluate_held_out
from scripts.train import train_pipeline
from vsl.dataset import landmarks_to_row, save_landmarks_csv
from vsl.modeling import THRESHOLDS


class _ScaledStubModel:
    """Deterministic picklable classifier with deliberately reversed class ordering."""

    def __init__(self, reversed_classes: list[str]) -> None:
        self.classes_ = np.asarray(reversed_classes, dtype=object)
        self._reversed_classes = list(reversed_classes)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.zeros((len(X), len(self._reversed_classes)), dtype=np.float64)
        mapping = {
            0: "B",  # A -> B (count 3)
            1: "A",  # B -> A (count 2)
            2: "D",  # C -> D (count 1)
            3: "E",  # D -> E (count 1)
            4: "G",  # E -> G (count 1)
            5: "H",  # G -> H (count 1)
            6: "H",  # H -> H (correct, count 1)
        }
        for i, row in enumerate(X):
            bucket = int(round(float(row[3]) * 100.0))
            pred_cls = mapping[bucket]
            pred_idx = self._reversed_classes.index(pred_cls)
            probs[i, pred_idx] = 0.9
            probs[i, (pred_idx + 1) % len(self._reversed_classes)] = 0.1
        return probs


def _make_base_hand(class_idx: int) -> np.ndarray:
    """Build a synthetic non-degenerate (21, 3) hand pose distinct per class."""
    pts = np.zeros((21, 3), dtype=np.float32)
    for i in range(1, 21):
        pts[i, 0] = 0.01 * i
        pts[i, 1] = 0.02 * (i % 5 + 1)
        pts[i, 2] = 0.005 * (i % 3)
    # Place distinct geometric signatures on fingertip landmarks.
    if class_idx == 0:
        pts[8] += np.array([0.08, 0.10, 0.0], dtype=np.float32)
    elif class_idx == 1:
        pts[12] += np.array([-0.08, 0.12, 0.02], dtype=np.float32)
    else:
        pts[20] += np.array([0.03, -0.09, 0.07], dtype=np.float32)
    return pts


def _write_synthetic_csv(
    out_csv: Path,
    classes: list[str],
    groups_per_class: int,
    samples_per_group: int,
    session_prefix: str,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for cls_idx, label in enumerate(classes):
        base = _make_base_hand(cls_idx)
        for g_idx in range(groups_per_class):
            source_id = f"{session_prefix}_{label}_{g_idx}"
            for _ in range(samples_per_group):
                noise = rng.normal(0.0, 0.003, size=base.shape).astype(np.float32)
                shift = rng.uniform(-0.02, 0.02, size=(1, 3)).astype(np.float32)
                rows.append(landmarks_to_row(label, source_id, base + noise + shift))
    save_landmarks_csv(rows, out_csv)


def test_resolve_labels_explicit_csv() -> None:
    assert resolve_labels(labels_arg=" a, b , Đ, a, ") == ["A", "B", "Đ"]


def test_resolve_labels_from_json(tmp_path: Path) -> None:
    labels_json = tmp_path / "labels.json"
    labels_json.write_text(
        json.dumps({"classes": ["b", "a", "đ", "b"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert resolve_labels(labels_json=labels_json) == ["B", "A", "Đ"]


def test_resolve_labels_precedence(tmp_path: Path) -> None:
    labels_json = tmp_path / "labels.json"
    labels_json.write_text(
        json.dumps({"classes": ["X", "Y"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert resolve_labels(labels_arg="c, d", labels_json=labels_json) == ["C", "D"]


def test_resolve_labels_fallback_default(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    resolved = resolve_labels(labels_json=missing)
    assert resolved == list(DEFAULT_VSL_LABELS)
    assert len(resolved) == 23
    assert {"A", "Đ", "Y"}.issubset(resolved)
    assert {"F", "J", "W", "Z"}.isdisjoint(resolved)


def test_resolve_labels_invalid_empty_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_labels(labels_arg=" , , ")

    bad_json = tmp_path / "labels.json"
    bad_json.write_text(json.dumps({"classes": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_labels(labels_json=bad_json)


def test_evaluate_held_out_end_to_end(tmp_path: Path) -> None:
    classes = ["A", "B", "C"]
    train_csv = tmp_path / "data" / "train_landmarks.csv"
    test_csv = tmp_path / "test" / "laptop_test_landmarks.csv"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    _write_synthetic_csv(
        train_csv, classes, groups_per_class=6, samples_per_group=2, session_prefix="pub", seed=42
    )
    _write_synthetic_csv(
        test_csv, classes, groups_per_class=3, samples_per_group=2, session_prefix="lap", seed=99
    )

    train_pipeline(
        train_csv=train_csv,
        models_dir=models_dir,
        reports_dir=tmp_path / "train_reports",
        n_splits=3,
        random_state=42,
    )

    summary = evaluate_held_out(
        test_csv=test_csv,
        models_dir=models_dir,
        reports_dir=reports_dir,
    )

    summary_path = reports_dir / "laptop_evaluation_summary.json"
    cm_path = reports_dir / "laptop_confusion_matrix.png"
    ablation_path = reports_dir / "laptop_ablation_comparison.csv"
    threshold_path = reports_dir / "laptop_threshold_curve.csv"

    assert summary_path.is_file()
    assert cm_path.is_file()
    assert ablation_path.is_file()
    assert threshold_path.is_file()

    assert cm_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded == summary
    assert loaded["classes"] == classes
    assert loaded["n_test_samples"] == 18
    assert 0.0 <= loaded["accuracy"] <= 1.0
    assert 0.0 <= loaded["macro_f1"] <= 1.0
    assert set(loaded["per_class_f1"].keys()) == set(classes)
    assert isinstance(loaded["top5_confused_pairs"], list)
    assert loaded["mean_inference_ms"] >= 0.0
    assert loaded["ablation_evaluated"] is True
    assert loaded["feature_version"] == "world_wrist_l2_v1"

    ablation_df = pd.read_csv(ablation_path)
    assert list(ablation_df.columns) == ["mode", "model", "accuracy", "macro_f1"]
    assert list(ablation_df["mode"]) == ["raw", "normalized", "normalized_augmented"]

    threshold_df = pd.read_csv(threshold_path)
    assert list(threshold_df.columns) == [
        "threshold",
        "accepted_rate",
        "abstention_rate",
        "accepted_accuracy",
        "overall_accuracy",
    ]
    assert len(threshold_df) == len(THRESHOLDS)


def test_evaluate_held_out_without_ablation_bundle(tmp_path: Path) -> None:
    classes = ["A", "B", "C"]
    train_csv = tmp_path / "data" / "train_landmarks.csv"
    test_csv = tmp_path / "test" / "laptop_test_landmarks.csv"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    _write_synthetic_csv(
        train_csv, classes, groups_per_class=4, samples_per_group=2, session_prefix="pub", seed=7
    )
    _write_synthetic_csv(
        test_csv, classes, groups_per_class=2, samples_per_group=2, session_prefix="lap", seed=8
    )

    train_pipeline(
        train_csv=train_csv,
        models_dir=models_dir,
        reports_dir=tmp_path / "train_reports",
        n_splits=2,
        random_state=7,
    )
    (models_dir / "ablation_models.joblib").unlink()

    summary = evaluate_held_out(test_csv=test_csv, models_dir=models_dir, reports_dir=reports_dir)

    assert summary["ablation_evaluated"] is False
    assert (reports_dir / "laptop_evaluation_summary.json").is_file()
    assert (reports_dir / "laptop_confusion_matrix.png").is_file()
    assert (reports_dir / "laptop_threshold_curve.csv").is_file()
    assert not (reports_dir / "laptop_ablation_comparison.csv").exists()


def test_evaluate_held_out_aligns_classes_and_ranks_confused_pairs(tmp_path: Path) -> None:
    classes = ["A", "B", "C", "D", "E", "G", "H"]
    reversed_classes = list(reversed(classes))

    def make_pt(key: int) -> np.ndarray:
        pts = np.zeros((21, 3), dtype=np.float32)
        pts[1, 0] = float(key)
        pts[20, 1] = 100.0
        return pts

    rows: list[dict[str, object]] = []
    counts = [("A", 0, 3), ("B", 1, 2), ("C", 2, 1), ("D", 3, 1), ("E", 4, 1), ("G", 5, 1), ("H", 6, 1)]
    for lbl, key, n in counts:
        for i in range(n):
            rows.append(landmarks_to_row(lbl, f"s_{lbl}_{i}", make_pt(key)))

    test_csv = tmp_path / "test.csv"
    save_landmarks_csv(rows, test_csv)

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    joblib.dump(
        {
            "model": _ScaledStubModel(reversed_classes),
            "classes": classes,
            "feature_version": "world_wrist_l2_v1",
            "default_threshold": 0.70,
            "model_name": "stub_model",
            "sklearn_version": "1.10.0",
            "cv_macro_f1": 0.5,
        },
        models_dir / "vsl_model.joblib",
    )

    summary = evaluate_held_out(
        test_csv=test_csv,
        models_dir=models_dir,
        reports_dir=tmp_path / "reports",
    )

    assert summary["accuracy"] == pytest.approx(0.1)
    assert len(summary["top5_confused_pairs"]) == 5
    assert summary["top5_confused_pairs"][0] == {"true": "A", "predicted": "B", "count": 3}
    assert summary["top5_confused_pairs"][1] == {"true": "B", "predicted": "A", "count": 2}
    assert all(pair["count"] == 1 for pair in summary["top5_confused_pairs"][2:])


def test_evaluate_held_out_empty_csv_raises(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    save_landmarks_csv([], empty_csv)
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    with pytest.raises(ValueError):
        evaluate_held_out(empty_csv, models_dir, tmp_path / "reports")


def test_cli_help_collect_and_evaluate() -> None:
    collect_proc = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "collect_landmarks.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert collect_proc.returncode == 0, collect_proc.stderr
    for flag in ("--labels-json", "--labels", "--output", "--session-id", "--samples-per-class", "--model-path", "--camera", "--append"):
        assert flag in collect_proc.stdout

    eval_proc = subprocess.run(
        [sys.executable, str(_ROOT / "scripts" / "evaluate.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, eval_proc.stderr
    for flag in ("--test-csv", "--models-dir", "--reports-dir"):
        assert flag in eval_proc.stdout
