"""Train and compare 4 VSL classifiers with grouped CV, ablation, and bundle export.

Big picture:
    This is the main training CLI script (`python scripts/train.py`).
    Given one or more extracted landmark CSVs (e.g., QIPEDC + Roboflow = 3,204
    samples across 39 VSL classes), it runs the complete scientific training pipeline:
      1. Compare 4 models (KNN, RandomForest, SVM-RBF, MLP) via leak-free 5-fold
         grouped cross-validation -> saves `reports/cv_model_comparison.csv`.
      2. Pick the winning model (highest Macro-F1 -> `mlp`) and run the 3-stage
         ablation (`raw` -> `normalized` -> `normalized_augmented`) -> saves
         `reports/cv_ablation.csv`.
      3. Sweep confidence thresholds (0.50..0.90) on out-of-fold probabilities
         to pick the best `default_threshold` -> saves `reports/cv_threshold_curve.csv`.
      4. Fit the winning model on 100% of the training data and export:
         - `models/vsl_model.joblib` (production classifier loaded by FastAPI)
         - `models/labels.json` (human-readable class list & metadata)
         - `models/ablation_models.joblib` (all 3 ablation modes for held-out testing)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.dataset import load_landmarks_csv
from vsl.modeling import (
    ABLATION_MODES,
    THRESHOLDS,
    compute_threshold_curve,
    fit_full_model,
    run_ablation_cv,
    run_grouped_cv,
    save_model_bundle,
    select_default_threshold,
)


def load_training_data(
    train_csv: Path,
    extra_train_csvs: Sequence[Path] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and merge the primary training CSV plus any `--extra-train-csv` datasets.

    Example:
        Combining Kaggle QIPEDC (`qipedc_landmarks.csv`) with Roboflow HCMUT
        (`roboflow_landmarks.csv`) into one `(points, labels, source_ids)` dataset.
    """
    csv_paths = [Path(train_csv)]
    if extra_train_csvs:
        csv_paths.extend(Path(p) for p in extra_train_csvs)

    pts_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    groups_list: list[np.ndarray] = []

    for csv_path in csv_paths:
        pts, labels, source_ids = load_landmarks_csv(csv_path)
        if len(pts) == 0:
            continue
        pts_list.append(pts)
        labels_list.append(labels)
        groups_list.append(source_ids)

    if not pts_list:
        raise ValueError("No training landmark rows found in provided CSV files.")

    return (
        np.concatenate(pts_list, axis=0),
        np.concatenate(labels_list, axis=0),
        np.concatenate(groups_list, axis=0),
    )


def train_pipeline(
    train_csv: Path,
    models_dir: Path,
    reports_dir: Path,
    extra_train_csvs: Sequence[Path] | None = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, object]:
    """Execute the full training, comparison, ablation, threshold-tuning, and export flow.

    Args:
        train_csv: Primary landmark CSV path.
        models_dir: Output folder for `.joblib` bundles and `labels.json`.
        reports_dir: Output folder for CV report CSV tables.
        extra_train_csvs: Optional additional landmark CSVs to concatenate.
        n_splits: Number of grouped cross-validation folds (default: 5).
        random_state: Random seed for reproducible training.

    Returns:
        Summary dictionary with winner model name, metrics, threshold, and output paths.
    """
    points, labels, source_ids = load_training_data(train_csv, extra_train_csvs)
    classes = [str(c) for c in sorted(np.unique(labels))]
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes to train, got {classes}")

    models_out = Path(models_dir)
    reports_out = Path(reports_dir)
    models_out.mkdir(parents=True, exist_ok=True)
    reports_out.mkdir(parents=True, exist_ok=True)

    # Step 1: Benchmark KNN, RandomForest, SVM-RBF, and MLP on the same 5 group folds.
    cv_comparison_df, oof_probs = run_grouped_cv(
        points,
        labels,
        source_ids,
        mode="normalized_augmented",
        n_splits=n_splits,
        random_state=random_state,
    )
    winner_row = cv_comparison_df.iloc[0]
    winner_name = str(winner_row["model"])
    winner_cv_f1 = float(winner_row["macro_f1"])

    # Step 2: Run 3-stage ablation (raw -> normalized -> normalized_augmented) on the winner.
    cv_ablation_df = run_ablation_cv(
        points,
        labels,
        source_ids,
        model_name=winner_name,
        n_splits=n_splits,
        random_state=random_state,
    )

    # Step 3: Tune the confidence rejection threshold using out-of-fold probabilities.
    threshold_curve_df = compute_threshold_curve(
        labels,
        oof_probs[winner_name],
        classes,
        thresholds=THRESHOLDS,
    )
    default_threshold = select_default_threshold(threshold_curve_df, fallback=0.70)

    # Step 4: Train final full-dataset models (all 3 ablation modes + production winner).
    ablation_models = {
        mode: fit_full_model(
            points,
            labels,
            model_name=winner_name,
            mode=mode,
            random_state=random_state,
        )
        for mode in ABLATION_MODES
    }
    best_model = ablation_models["normalized_augmented"]

    # Step 5: Write model bundles and CSV reports to disk.
    bundle_path = models_out / "vsl_model.joblib"
    labels_path = models_out / "labels.json"
    ablation_bundle_path = models_out / "ablation_models.joblib"

    save_model_bundle(
        bundle_path=bundle_path,
        labels_path=labels_path,
        model=best_model,
        classes=classes,
        model_name=winner_name,
        default_threshold=default_threshold,
        cv_macro_f1=winner_cv_f1,
    )
    joblib.dump(
        {
            "model_name": winner_name,
            "classes": classes,
            "models": ablation_models,
        },
        ablation_bundle_path,
    )

    comparison_csv = reports_out / "cv_model_comparison.csv"
    ablation_csv = reports_out / "cv_ablation.csv"
    threshold_csv = reports_out / "cv_threshold_curve.csv"

    cv_comparison_df.to_csv(comparison_csv, index=False)
    cv_ablation_df.to_csv(ablation_csv, index=False)
    threshold_curve_df.to_csv(threshold_csv, index=False)

    print("Grouped CV Model Comparison (normalized_augmented):")
    print(cv_comparison_df.to_string(index=False))
    print(f"\nSelected model: {winner_name} (CV macro-F1={winner_cv_f1:.4f})")
    print(f"Selected default threshold: {default_threshold:.2f}")
    print("\nGrouped CV Ablation:")
    print(cv_ablation_df.to_string(index=False))
    print("\nCV Threshold Curve:")
    print(threshold_curve_df.to_string(index=False))
    print(
        f"\nSaved artifacts to {models_out} and {reports_out}."
    )

    return {
        "model_name": winner_name,
        "classes": classes,
        "cv_macro_f1": winner_cv_f1,
        "default_threshold": default_threshold,
        "bundle_path": bundle_path,
        "ablation_bundle_path": ablation_bundle_path,
        "labels_path": labels_path,
        "comparison_csv": comparison_csv,
        "ablation_csv": ablation_csv,
        "threshold_csv": threshold_csv,
    }


def main() -> None:
    """Command-line entry point (`python scripts/train.py --train-csv ...`)."""
    parser = argparse.ArgumentParser(
        description="Train VSL landmark classifiers with leak-free grouped CV."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data/processed/train_landmarks.csv"),
        help="Primary training landmarks CSV file.",
    )
    parser.add_argument(
        "--extra-train-csv",
        action="extend",
        nargs="+",
        type=Path,
        default=None,
        help="Optional extra disjoint training landmark CSV file(s).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory to write vsl_model.joblib, ablation_models.joblib, and labels.json.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory to write CV comparison, ablation, and threshold curve CSVs.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Maximum number of grouped cross-validation folds.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    train_pipeline(
        train_csv=args.train_csv,
        extra_train_csvs=args.extra_train_csv,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        n_splits=args.n_splits,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
