"""Huấn luyện và so sánh 4 mô hình phân loại VSL bằng kiểm định chéo theo nhóm, ablation và xuất gói mô hình.

Tổng quan:
    Đây là script dòng lệnh huấn luyện chính (`python scripts/train.py`).
    Từ một hoặc nhiều file CSV điểm mốc đã trích (vd ghép QIPEDC + Roboflow = 3.204
    mẫu cho 39 lớp VSL), script chạy trọn bộ quy trình thực nghiệm:
      1. So sánh 4 mô hình (KNN, RandomForest, SVM-RBF, MLP) bằng kiểm định chéo
         5-fold theo nhóm (không rò rỉ dữ liệu) -> lưu `reports/cv_model_comparison.csv`.
      2. Chọn mô hình thắng cuộc (Macro-F1 cao nhất -> `mlp`) và chạy thí nghiệm
         ablation 3 mức (`raw` -> `normalized` -> `normalized_augmented`) -> lưu
         `reports/cv_ablation.csv`.
      3. Quét đường cong ngưỡng tin cậy (0.50..0.90) trên xác suất out-of-fold để
         chọn `default_threshold` tối ưu -> lưu `reports/cv_threshold_curve.csv`.
      4. Huấn luyện mô hình thắng cuộc trên 100% tập train và xuất ra:
         - `models/vsl_model.joblib` (mô hình chính chạy trên FastAPI)
         - `models/labels.json` (danh sách 39 lớp và siêu dữ liệu dễ đọc)
         - `models/ablation_models.joblib` (cả 3 bản ablation để chấm trên tập laptop)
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
    """Đọc và ghép nối file CSV huấn luyện chính cùng các file bổ sung (`--extra-train-csv`).

    Ví dụ:
        Ghép bộ Kaggle QIPEDC (`train_landmarks.csv`) với bộ Roboflow ĐH Bách Khoa
        (`roboflow_landmarks.csv`) thành một bộ `(points, labels, source_ids)` thống nhất.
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
    """Chạy toàn bộ chuỗi huấn luyện: so sánh 4 mô hình, ablation, chọn ngưỡng và xuất file.

    Tham số:
        train_csv: Đường dẫn file CSV điểm mốc chính.
        models_dir: Thư mục lưu các file `.joblib` và `labels.json`.
        reports_dir: Thư mục lưu các bảng báo cáo kết quả CV (`.csv`).
        extra_train_csvs: Danh sách file CSV điểm mốc bổ sung để ghép chung (tùy chọn).
        n_splits: Số fold kiểm định chéo theo nhóm (mặc định: 5).
        random_state: Seed cố định để tái lập kết quả.

    Trả về:
        Dictionary tóm tắt tên mô hình thắng cuộc, điểm CV, ngưỡng mặc định và đường dẫn file đã xuất.
    """
    points, labels, source_ids = load_training_data(train_csv, extra_train_csvs)
    classes = [str(c) for c in sorted(np.unique(labels))]
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes to train, got {classes}")

    models_out = Path(models_dir)
    reports_out = Path(reports_dir)
    models_out.mkdir(parents=True, exist_ok=True)
    reports_out.mkdir(parents=True, exist_ok=True)

    # Bước 1: So sánh KNN, RandomForest, SVM-RBF và MLP trên cùng 5 fold chia nhóm.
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

    # Bước 2: Chạy thí nghiệm ablation 3 mức trên mô hình thắng cuộc.
    cv_ablation_df = run_ablation_cv(
        points,
        labels,
        source_ids,
        model_name=winner_name,
        n_splits=n_splits,
        random_state=random_state,
    )

    # Bước 3: Chọn ngưỡng tin cậy mặc định dựa trên xác suất out-of-fold của mô hình thắng cuộc.
    threshold_curve_df = compute_threshold_curve(
        labels,
        oof_probs[winner_name],
        classes,
        thresholds=THRESHOLDS,
    )
    default_threshold = select_default_threshold(threshold_curve_df, fallback=0.70)

    # Bước 4: Train bản cuối cùng trên toàn bộ dữ liệu (gồm cả 3 bản ablation + bản chính thức).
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

    # Bước 5: Lưu các file mô hình và bảng báo cáo CSV xuống ổ đĩa.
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
    """Điểm vào dòng lệnh (`python scripts/train.py --train-csv ...`)."""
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
