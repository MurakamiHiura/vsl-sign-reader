from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vsl.dataset import landmarks_to_row, save_landmarks_csv
from vsl.landmarks import FEATURE_DIM, augment_landmarks, normalize_landmarks
from vsl.modeling import (
    FEATURE_VERSION,
    THRESHOLDS,
    build_candidate_models,
    compute_threshold_curve,
    featurize_dataset,
    run_ablation_cv,
    run_grouped_cv,
    save_model_bundle,
    select_default_threshold,
)


def _synthetic_landmark_data(
    classes: list[str] | None = None,
    groups_per_class: int = 6,
    copies_per_group: int = 2,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    points, labels, source_ids = [], [], []
    class_list = classes or ["A", "B", "C"]
    for c_idx, cls in enumerate(class_list):
        base = np.zeros((21, 3), dtype=np.float32)
        base[1:, 0] = np.linspace(0.01, 0.1, 20)
        base[1:, 1] = (c_idx - 1) * 0.08
        for g in range(groups_per_class):
            for _ in range(copies_per_group):
                pts = base + rng.normal(0, 0.003, size=(21, 3)).astype(np.float32)
                points.append(pts)
                labels.append(cls)
                source_ids.append(f"{cls}_src_{g}")
    return np.stack(points), np.array(labels), np.array(source_ids)


def _write_landmark_csv(
    csv_path: Path,
    points: np.ndarray,
    labels: np.ndarray,
    source_ids: np.ndarray,
) -> None:
    rows = [
        landmarks_to_row(str(lbl), str(src), pts)
        for pts, lbl, src in zip(points, labels, source_ids, strict=True)
    ]
    save_landmarks_csv(rows, csv_path)


def test_build_candidate_models_matches_spec():
    models = build_candidate_models(random_state=42)
    assert list(models.keys()) == ["knn", "random_forest", "svm_rbf", "mlp"]

    for scaled_name in ("knn", "svm_rbf", "mlp"):
        est = models[scaled_name]
        assert isinstance(est, Pipeline)
        assert isinstance(est.steps[0][1], StandardScaler)

    assert isinstance(models["random_forest"], RandomForestClassifier)
    assert models["random_forest"].n_estimators == 200
    assert models["knn"].named_steps["clf"].n_neighbors == 5
    assert models["knn"].named_steps["clf"].weights == "distance"
    svm_clf = models["svm_rbf"].named_steps["clf"]
    assert isinstance(svm_clf, CalibratedClassifierCV)
    assert svm_clf.ensemble is False
    assert isinstance(svm_clf.estimator, SVC)
    assert svm_clf.estimator.kernel == "rbf"
    assert svm_clf.estimator.C == 10.0
    assert models["mlp"].named_steps["clf"].hidden_layer_sizes == (128, 64)
    assert models["mlp"].named_steps["clf"].max_iter == 500
    assert models["mlp"].named_steps["clf"].early_stopping is True


def test_featurize_dataset_modes_determinism_and_immutability():
    pts, y, _ = _synthetic_landmark_data(groups_per_class=2, copies_per_group=1)
    pts_before = pts.copy()

    X_raw, y_raw = featurize_dataset(pts, y, mode="raw")
    assert X_raw.shape == (len(pts), FEATURE_DIM)
    assert X_raw.dtype == np.float32
    np.testing.assert_array_equal(y_raw, y)

    X_norm, y_norm = featurize_dataset(pts, y, mode="normalized")
    assert X_norm.shape == (len(pts), FEATURE_DIM)
    assert X_norm.dtype == np.float32
    np.testing.assert_allclose(X_norm[0], normalize_landmarks(pts[0]), atol=1e-6)
    np.testing.assert_array_equal(y_norm, y)

    X_aug_1, y_aug_1 = featurize_dataset(
        pts, y, mode="normalized_augmented", rng=np.random.default_rng(123)
    )
    X_aug_2, y_aug_2 = featurize_dataset(
        pts, y, mode="normalized_augmented", rng=np.random.default_rng(123)
    )
    assert X_aug_1.shape == (len(pts) * 4, FEATURE_DIM)
    assert X_aug_1.dtype == np.float32
    np.testing.assert_allclose(X_aug_1, X_aug_2, atol=1e-6)
    np.testing.assert_array_equal(y_aug_1, y_aug_2)
    np.testing.assert_array_equal(pts, pts_before)

    with pytest.raises(ValueError):
        featurize_dataset(pts, y, mode="invalid_mode")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        featurize_dataset(pts, y[:-1], mode="raw")


def test_grouped_cv_compares_four_models_without_leakage():
    # Use 4 copies per group (192 augmented train rows/fold) so MLP early stopping
    # does not halt prematurely on a 10-sample validation slice after jitter was
    # fixed from raw meters to hand-normalized scale.
    pts, y, groups = _synthetic_landmark_data(copies_per_group=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df, oof = run_grouped_cv(
            pts, y, groups, mode="normalized_augmented", n_splits=3
        )
    assert caught == [], f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert list(df.columns) == ["model", "accuracy", "macro_f1"]
    assert set(df["model"]) == set(build_candidate_models().keys())
    assert df["macro_f1"].is_monotonic_decreasing
    assert (df["macro_f1"] > 0.85).all()
    assert oof["svm_rbf"].shape == (len(y), 3)
    for model_name, probs in oof.items():
        assert probs.shape == (len(y), 3), model_name
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_grouped_cv_zero_group_overlap_and_augments_train_only(monkeypatch):
    import vsl.modeling as modeling_mod

    pts, y, groups = _synthetic_landmark_data(groups_per_class=3, copies_per_group=2)
    # Encode sample index into wrist x coordinate to trace exact train/val membership.
    for idx in range(len(pts)):
        pts[idx, 0, 0] = float(idx) * 1e-3

    # Record every split yielded by _make_group_splits.
    recorded_splits: list[tuple[np.ndarray, np.ndarray]] = []
    orig_make_splits = modeling_mod._make_group_splits

    def spy_splits(labels_arr, source_ids_arr, n_splits=5, random_state=42):
        splits = orig_make_splits(
            labels_arr, source_ids_arr, n_splits=n_splits, random_state=random_state
        )
        recorded_splits.extend(splits)
        return splits

    monkeypatch.setattr(modeling_mod, "_make_group_splits", spy_splits)

    # Record which sample indices are ever passed to augment_landmarks.
    augmented_indices: list[int] = []

    def spy_augment(points_21x3, rng, *args, **kwargs):
        idx = int(round(float(points_21x3[0, 0]) / 1e-3))
        augmented_indices.append(idx)
        return augment_landmarks(points_21x3, rng, *args, **kwargs)

    monkeypatch.setattr(modeling_mod, "augment_landmarks", spy_augment)

    modeling_mod.run_grouped_cv(
        pts, y, groups, mode="normalized_augmented", n_splits=3, random_state=11
    )

    assert len(recorded_splits) == 3
    for train_idx, val_idx in recorded_splits:
        train_groups = set(groups[train_idx])
        val_groups = set(groups[val_idx])
        assert train_groups.isdisjoint(val_groups)

    # Each sample is augmented only in folds where it belongs to train (2 of 3 folds).
    counts = pd.Series(augmented_indices).value_counts()
    assert len(counts) == len(pts)
    assert (counts == 2).all()


def test_grouped_cv_clamps_n_splits_and_handles_small_mlp_fold():
    pts, y, groups = _synthetic_landmark_data(
        classes=["A", "B", "C"], groups_per_class=2, copies_per_group=2
    )
    # 6 unique groups total, request 10 splits -> clamps to 6 (tiny train folds:
    # min class count 2 for CalibratedClassifierCV, val_size=1 < 3 for MLP early stopping).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df, oof = run_grouped_cv(
            pts, y, groups, mode="normalized", n_splits=10, random_state=42
        )
    assert caught == [], f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert set(df["model"]) == set(build_candidate_models().keys())
    assert oof["mlp"].shape == (len(y), 3)


def test_grouped_cv_falls_back_to_group_kfold(monkeypatch):
    import vsl.modeling as modeling_mod

    pts, y, groups = _synthetic_landmark_data(groups_per_class=3, copies_per_group=1)

    class FailingStratifiedGroupKFold:
        def __init__(self, *args, **kwargs):
            pass

        def split(self, X, y, groups):
            raise ValueError("Cannot stratify groups")

    monkeypatch.setattr(
        modeling_mod, "StratifiedGroupKFold", FailingStratifiedGroupKFold
    )
    df, oof = modeling_mod.run_grouped_cv(
        pts, y, groups, mode="normalized", n_splits=3, random_state=42
    )
    assert set(df["model"]) == set(build_candidate_models().keys())
    assert oof["knn"].shape == (len(y), 3)


def test_run_ablation_cv_returns_three_stages():
    pts, y, groups = _synthetic_landmark_data()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ablation_df = run_ablation_cv(
            pts, y, groups, model_name="svm_rbf", n_splits=3, random_state=42
        )
    assert caught == [], f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert list(ablation_df.columns) == ["mode", "model", "accuracy", "macro_f1"]
    assert list(ablation_df["mode"]) == [
        "raw",
        "normalized",
        "normalized_augmented",
    ]
    assert (ablation_df["model"] == "svm_rbf").all()
    assert (ablation_df["macro_f1"] > 0.85).all()

    with pytest.raises(ValueError):
        run_ablation_cv(pts, y, groups, model_name="unknown_model", n_splits=3)


def test_threshold_curve_monotone_abstention():
    y = np.array(["A", "B", "A", "B"])
    probs = np.array(
        [
            [0.95, 0.05],
            [0.40, 0.60],
            [0.80, 0.20],
            [0.55, 0.45],
        ]
    )
    curve = compute_threshold_curve(y, probs, ["A", "B"])
    assert list(curve["threshold"]) == list(THRESHOLDS)
    assert list(curve.columns) == [
        "threshold",
        "accepted_rate",
        "abstention_rate",
        "accepted_accuracy",
        "overall_accuracy",
    ]
    assert curve["abstention_rate"].is_monotonic_increasing
    np.testing.assert_allclose(
        curve["accepted_rate"] + curve["abstention_rate"], 1.0, atol=1e-9
    )
    row_080 = curve.loc[curve["threshold"] == 0.80].iloc[0]
    assert row_080["accepted_rate"] == pytest.approx(0.50)
    assert row_080["accepted_accuracy"] == pytest.approx(1.0)
    assert row_080["overall_accuracy"] == pytest.approx(0.50)


def test_select_default_threshold_rules_and_fallback():
    # Tie on accepted_accuracy (0.95) among accepted_rate >= 0.70 -> pick higher (0.80).
    tie_curve = pd.DataFrame(
        {
            "threshold": [0.50, 0.60, 0.70, 0.80, 0.90],
            "accepted_rate": [1.00, 0.90, 0.80, 0.72, 0.50],
            "abstention_rate": [0.00, 0.10, 0.20, 0.28, 0.50],
            "accepted_accuracy": [0.85, 0.95, 0.90, 0.95, 1.00],
            "overall_accuracy": [0.85, 0.855, 0.72, 0.684, 0.50],
        }
    )
    assert select_default_threshold(tie_curve, fallback=0.70) == pytest.approx(0.80)

    # No row has accepted_rate >= 0.70 -> fallback.
    low_accept_curve = pd.DataFrame(
        {
            "threshold": [0.50, 0.60, 0.70],
            "accepted_rate": [0.65, 0.50, 0.30],
            "abstention_rate": [0.35, 0.50, 0.70],
            "accepted_accuracy": [0.90, 0.95, 1.00],
            "overall_accuracy": [0.585, 0.475, 0.30],
        }
    )
    assert select_default_threshold(low_accept_curve, fallback=0.70) == pytest.approx(
        0.70
    )


def test_save_model_bundle_writes_joblib_and_labels_json(tmp_path: Path):
    model = build_candidate_models()["knn"]
    X = np.random.default_rng(0).normal(size=(10, 63)).astype(np.float32)
    y = np.array(["A"] * 5 + ["Đ"] * 5)
    model.fit(X, y)
    bundle_p = tmp_path / "models" / "vsl_model.joblib"
    labels_p = tmp_path / "models" / "labels.json"
    save_model_bundle(bundle_p, labels_p, model, ["A", "Đ"], "knn", 0.70, 0.95)

    loaded = joblib.load(bundle_p)
    assert set(loaded.keys()) == {
        "model",
        "classes",
        "feature_version",
        "default_threshold",
        "model_name",
        "sklearn_version",
        "cv_macro_f1",
    }
    assert loaded["feature_version"] == FEATURE_VERSION
    assert loaded["classes"] == ["A", "Đ"]
    assert loaded["model_name"] == "knn"
    assert loaded["default_threshold"] == pytest.approx(0.70)
    assert loaded["cv_macro_f1"] == pytest.approx(0.95)

    assert labels_p.exists()
    labels_json = json.loads(labels_p.read_text(encoding="utf-8"))
    assert labels_json["classes"] == ["A", "Đ"]
    assert labels_json["feature_version"] == FEATURE_VERSION
    assert labels_json["default_threshold"] == pytest.approx(0.70)


def test_train_pipeline_end_to_end_with_extra_train_csv(tmp_path: Path):
    from scripts.train import train_pipeline

    pts_main, y_main, grp_main = _synthetic_landmark_data(
        classes=["A", "B", "Đ"], groups_per_class=4, copies_per_group=2, seed=7
    )
    pts_extra, y_extra, grp_extra = _synthetic_landmark_data(
        classes=["A", "B", "Đ"], groups_per_class=2, copies_per_group=1, seed=99
    )
    grp_extra = np.array([f"extra_{g}" for g in grp_extra])

    train_csv = tmp_path / "data" / "train_landmarks.csv"
    extra_csv = tmp_path / "data" / "extra_landmarks.csv"
    _write_landmark_csv(train_csv, pts_main, y_main, grp_main)
    _write_landmark_csv(extra_csv, pts_extra, y_extra, grp_extra)

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        summary = train_pipeline(
            train_csv=train_csv,
            extra_train_csvs=[extra_csv],
            models_dir=models_dir,
            reports_dir=reports_dir,
            n_splits=3,
            random_state=42,
        )
    assert caught == [], f"Unexpected warnings: {[str(w.message) for w in caught]}"

    expected_files = [
        models_dir / "vsl_model.joblib",
        models_dir / "ablation_models.joblib",
        models_dir / "labels.json",
        reports_dir / "cv_model_comparison.csv",
        reports_dir / "cv_ablation.csv",
        reports_dir / "cv_threshold_curve.csv",
    ]
    for path in expected_files:
        assert path.is_file() and path.stat().st_size > 0, f"Missing {path}"

    bundle = joblib.load(models_dir / "vsl_model.joblib")
    assert bundle["classes"] == ["A", "B", "Đ"]
    assert bundle["feature_version"] == FEATURE_VERSION
    assert bundle["model_name"] == summary["model_name"]
    sample_feat = normalize_landmarks(pts_main[0]).reshape(1, -1)
    probs = bundle["model"].predict_proba(sample_feat)
    assert probs.shape == (1, 3)

    ablation_bundle = joblib.load(models_dir / "ablation_models.joblib")
    assert ablation_bundle["model_name"] == summary["model_name"]
    assert ablation_bundle["classes"] == ["A", "B", "Đ"]
    assert set(ablation_bundle["models"].keys()) == {
        "raw",
        "normalized",
        "normalized_augmented",
    }

    labels_meta = json.loads((models_dir / "labels.json").read_text(encoding="utf-8"))
    assert labels_meta["classes"] == ["A", "B", "Đ"]

    comp_df = pd.read_csv(reports_dir / "cv_model_comparison.csv")
    assert len(comp_df) == 4
    assert list(comp_df.columns) == ["model", "accuracy", "macro_f1"]

    ablation_df = pd.read_csv(reports_dir / "cv_ablation.csv")
    assert list(ablation_df["mode"]) == [
        "raw",
        "normalized",
        "normalized_augmented",
    ]

    curve_df = pd.read_csv(reports_dir / "cv_threshold_curve.csv")
    assert list(curve_df["threshold"]) == list(THRESHOLDS)


def test_train_cli_help():
    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "train.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--train-csv" in result.stdout
    assert "--extra-train-csv" in result.stdout
    assert "--models-dir" in result.stdout
    assert "--reports-dir" in result.stdout
    assert "--n-splits" in result.stdout
