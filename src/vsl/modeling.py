"""Huấn luyện kiểm định chéo theo nhóm, so sánh 4 mô hình, thử nghiệm ablation và xuất gói mô hình.

Tổng quan:
    Đây là phần lõi Học máy (Machine Learning) của toàn bộ đồ án. Từ tập tọa độ
    3D bàn tay đã trích xuất (mỗi mẫu = 21 khớp x 3 tọa độ), module này thực hiện:
      1. Khởi tạo 4 thuật toán phân loại khác nhau của scikit-learn (KNN, RandomForest, SVM-RBF, MLP).
      2. Chấm điểm công bằng cả 4 mô hình bằng **Kiểm định chéo theo nhóm (Grouped CV)**
         để các khung hình/bản sao từ cùng một ảnh hoặc video gốc không bao giờ bị
         tách sang cả hai phía train và validation (chống rò rỉ dữ liệu).
      3. Chạy thử nghiệm **Ablation 3 mức** (`raw` -> `normalized` -> `normalized_augmented`)
         để chứng minh bước chuẩn hóa và tăng cường dữ liệu thật sự làm tăng độ chính xác.
      4. Chọn **ngưỡng tin cậy mặc định** (`default_threshold`) để biết khi nào chấp nhận
         chữ cái và khi nào báo "Không chắc chắn".
      5. Đóng gói mô hình thắng cuộc vào `models/vsl_model.joblib` và ghi thông tin
         dễ đọc vào `models/labels.json`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from vsl.landmarks import (
    FEATURE_DIM,
    NUM_LANDMARKS,
    augment_landmarks,
    normalize_landmarks,
    raw_landmarks_vector,
)

# Nhãn phiên bản đặc trưng lưu kèm trong file mô hình để đảm bảo train và dự đoán dùng chung công thức.
FEATURE_VERSION = "world_wrist_l2_v1"

# Các mức ngưỡng tin cậy đem ra quét khi chọn ngưỡng từ chối mặc định.
THRESHOLDS: tuple[float, ...] = (0.50, 0.60, 0.70, 0.80, 0.90)

# 3 chế độ đặc trưng dùng để đối chứng trong thí nghiệm ablation.
FeatureMode = Literal["raw", "normalized", "normalized_augmented"]
ABLATION_MODES: tuple[FeatureMode, ...] = (
    "raw",
    "normalized",
    "normalized_augmented",
)


def build_candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]:
    """Khởi tạo 4 mô hình phân loại ứng viên để so sánh chọn ra mô hình tốt nhất.

    4 mô hình được so sánh:
        - `knn`: K-Nearest Neighbors (k=5, có trọng số theo khoảng cách) — phân loại
          bằng cách tìm 5 bàn tay giống nhất trong tập huấn luyện.
        - `random_forest`: Rừng ngẫu nhiên gồm 200 cây quyết định cùng bỏ phiếu.
        - `svm_rbf`: Support Vector Machine nhân RBF kèm hiệu chỉnh xác suất.
        - `mlp`: Mạng nơ-ron đa tầng (2 lớp ẩn 128 -> 64 nơ-ron) có dừng sớm
          (early stopping) để tránh học thuộc lòng (overfitting).

    Lưu ý về `Pipeline([("scaler", StandardScaler()), ("clf", ...)])`:
        KNN, SVM và MLP hoạt động tốt nhất khi các cột đặc trưng có trung bình 0
        và độ lệch chuẩn 1. Đặt `StandardScaler` vào trong `Pipeline` đảm bảo bộ
        chuẩn hóa chỉ học từ tập train của từng fold (tuyệt đối không rò rỉ dữ liệu).

    Tham số:
        random_state: Seed cố định để mỗi lần chạy cho ra cùng một kết quả.

    Trả về:
        Dictionary ánh xạ `tên_mô_hình -> đối_tượng_mô_hình_chưa_train`.
    """
    return {
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
        ),
        "svm_rbf": Pipeline(
            [
                ("scaler", StandardScaler()),
                # scikit-learn 1.10 cảnh báo loại bỏ SVC(probability=True) ở bản 1.11;
                # bọc bằng CalibratedClassifierCV(..., ensemble=False) là cách chuẩn
                # để xuất xác suất dự đoán predict_proba() mà không sinh warning.
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            kernel="rbf",
                            C=10.0,
                            random_state=random_state,
                        ),
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "mlp": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        max_iter=500,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _validate_points_array(points: np.ndarray) -> np.ndarray:
    """Kiểm tra mảng nhiều mẫu bàn tay có đúng kích thước `(N, 21, 3)` và ép sang float32."""
    arr = np.asarray(points, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (NUM_LANDMARKS, 3):
        raise ValueError(
            f"Expected points array of shape (N, {NUM_LANDMARKS}, 3), got {arr.shape}"
        )
    return arr


def featurize_dataset(
    points: np.ndarray,
    labels: np.ndarray,
    mode: FeatureMode,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Biến đổi tập tọa độ `(N, 21, 3)` thành ma trận đặc trưng `X` và mảng nhãn `y`.

    3 chế độ:
        - `"raw"`: Duỗi phẳng tọa độ thô, không chuẩn hóa -> kích thước `(N, 63)`.
        - `"normalized"`: Dời gốc cổ tay + chia chuẩn L2 -> kích thước `(N, 63)`.
        - `"normalized_augmented"`: Sinh 4 biến thể cho mỗi bàn tay (gốc, lật gương,
          2 bản xoay+nhiễu) rồi chuẩn hóa tất cả -> kích thước `(4*N, 63)`.

    Tham số:
        points: Mảng tọa độ `(N, 21, 3)`.
        labels: Mảng nhãn 1 chiều dài `N`.
        mode: Chế độ trích đặc trưng.
        rng: Bộ sinh số ngẫu nhiên (chỉ dùng cho `"normalized_augmented"`).

    Trả về:
        Cặp `(X, y)` với `X` kích thước `(M, 63)` và `y` dài `M`.
    """
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unsupported feature mode: {mode!r}. Expected one of {ABLATION_MODES}")

    pts_arr = _validate_points_array(points)
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 1 or len(labels_arr) != len(pts_arr):
        raise ValueError(
            f"Expected 1D labels of length {len(pts_arr)}, got shape {labels_arr.shape}"
        )

    if len(pts_arr) == 0:
        return (
            np.empty((0, FEATURE_DIM), dtype=np.float32),
            labels_arr.copy(),
        )

    if mode == "raw":
        features = [raw_landmarks_vector(pt) for pt in pts_arr]
        return np.stack(features).astype(np.float32, copy=False), labels_arr.copy()

    if mode == "normalized":
        features = [normalize_landmarks(pt) for pt in pts_arr]
        return np.stack(features).astype(np.float32, copy=False), labels_arr.copy()

    # Chế độ "normalized_augmented": nhân mỗi mẫu gốc thành 4 biến thể thực tế.
    generator = rng if rng is not None else np.random.default_rng(42)
    features = []
    out_labels = []
    for pt, lbl in zip(pts_arr, labels_arr, strict=True):
        for variant in augment_landmarks(pt, generator):
            features.append(normalize_landmarks(variant))
            out_labels.append(lbl)
    return (
        np.stack(features).astype(np.float32, copy=False),
        np.asarray(out_labels, dtype=labels_arr.dtype),
    )


def _can_stratify_mlp_validation(y: np.ndarray, validation_fraction: float) -> bool:
    """Kiểm tra xem `y` có đủ mẫu mỗi lớp để MLP tự tách 10% làm tập dừng sớm hay không."""
    _, counts = np.unique(y, return_counts=True)
    n_classes = len(counts)
    n_samples = len(y)
    if n_classes < 2 or int(np.min(counts)) < 2:
        return False
    val_size = int(np.ceil(n_samples * validation_fraction))
    train_size = n_samples - val_size
    return val_size >= n_classes and train_size >= n_classes


def _fit_estimator(
    estimator: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> BaseEstimator:
    """Tạo bản sao và huấn luyện mô hình an toàn ngay cả trên tập dữ liệu rất nhỏ.

    Tại sao cần hàm bọc này:
        Trên các tập nhỏ (như khi chạy unit test chỉ có 10 mẫu), tính năng
        `early_stopping=True` của MLP hoặc 5-fold calibration của SVM có thể báo
        lỗi nếu một lớp có ít hơn 5 mẫu. Hàm này tự điều chỉnh tham số khi gặp
        fold quá nhỏ, còn trên tập thật 3.204 mẫu thì giữ nguyên cấu hình đầy đủ.
    """
    est = clone(estimator)
    _, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = int(np.min(class_counts)) if len(class_counts) > 0 else 0

    if isinstance(est, Pipeline):
        step_name, final_est = est.steps[-1]
        if (
            isinstance(final_est, MLPClassifier)
            and final_est.early_stopping
            and not _can_stratify_mlp_validation(y_train, final_est.validation_fraction)
        ):
            est.set_params(**{f"{step_name}__early_stopping": False})
        elif (
            isinstance(final_est, CalibratedClassifierCV)
            and final_est.cv is None
            and 2 <= min_class_count < 5
        ):
            est.set_params(**{f"{step_name}__cv": min_class_count})
    elif (
        isinstance(est, MLPClassifier)
        and est.early_stopping
        and not _can_stratify_mlp_validation(y_train, est.validation_fraction)
    ):
        est.set_params(early_stopping=False)
    elif (
        isinstance(est, CalibratedClassifierCV)
        and est.cv is None
        and 2 <= min_class_count < 5
    ):
        est.set_params(cv=min_class_count)

    try:
        est.fit(X_train, y_train)
    except ValueError as exc:
        # Dự phòng nếu bước chia tập dừng sớm nội bộ của MLP vẫn lỗi trên fold đặc biệt.
        msg = str(exc).lower()
        split_error = (
            "least populated class" in msg
            or "test_size" in msg
            or "train_size" in msg
        )
        if not split_error:
            raise
        if isinstance(est, Pipeline) and isinstance(est.steps[-1][1], MLPClassifier):
            step_name, mlp = est.steps[-1]
            if not mlp.early_stopping:
                raise
            est = clone(estimator)
            est.set_params(**{f"{step_name}__early_stopping": False})
            est.fit(X_train, y_train)
        elif isinstance(est, MLPClassifier) and est.early_stopping:
            est = clone(estimator)
            est.set_params(early_stopping=False)
            est.fit(X_train, y_train)
        else:
            raise
    return est


def _splits_are_valid(
    splits: list[tuple[np.ndarray, np.ndarray]],
    labels: np.ndarray,
    source_ids: np.ndarray,
) -> bool:
    """Kiểm tra mọi fold đều có dữ liệu ở cả 2 phía và không trùng bất kỳ `source_id` nào."""
    if not splits:
        return False
    multi_class = len(np.unique(labels)) >= 2
    for train_idx, val_idx in splits:
        if len(train_idx) == 0 or len(val_idx) == 0:
            return False
        # Kiểm tra chống rò rỉ nghiêm ngặt: không source_id nào được nằm ở cả train và val.
        if not set(source_ids[train_idx]).isdisjoint(set(source_ids[val_idx])):
            return False
        if multi_class and len(np.unique(labels[train_idx])) < 2:
            return False
    return True


def _make_group_splits(
    labels: np.ndarray,
    source_ids: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chia các fold kiểm định chéo theo nhóm sao cho tái lập được và không rò rỉ dữ liệu.

    Cách hoạt động:
        Ưu tiên `StratifiedGroupKFold` để cân bằng tỷ lệ các chữ cái ở cả 5 fold
        đồng thời giữ các mẫu có chung `source_id` ở cùng một phía. Nếu tập dữ liệu
        quá nhỏ không phân tầng được thì tự lùi về `GroupKFold`.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")

    unique_groups = np.unique(source_ids)
    effective_splits = min(int(n_splits), len(unique_groups))
    if effective_splits < 2:
        raise ValueError(
            f"Need at least 2 unique source_id groups for grouped CV, got {len(unique_groups)}"
        )

    dummy_x = np.zeros((len(labels), 1), dtype=np.float32)

    try:
        sgkf = StratifiedGroupKFold(
            n_splits=effective_splits,
            shuffle=True,
            random_state=random_state,
        )
        splits = [
            (train_idx, val_idx)
            for train_idx, val_idx in sgkf.split(dummy_x, labels, source_ids)
        ]
        if _splits_are_valid(splits, labels, source_ids):
            return splits
    except ValueError:
        pass

    gkf = GroupKFold(n_splits=effective_splits)
    splits = [
        (train_idx, val_idx)
        for train_idx, val_idx in gkf.split(dummy_x, labels, source_ids)
    ]
    if not _splits_are_valid(splits, labels, source_ids):
        raise ValueError("Unable to construct valid non-leaking grouped CV splits.")
    return splits


def _evaluate_models_on_splits(
    points: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    models: dict[str, BaseEstimator],
    mode: FeatureMode,
    random_state: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Huấn luyện và chấm điểm từng mô hình qua tất cả các fold, gom xác suất out-of-fold.

    Nguyên tắc chống rò rỉ quan trọng:
        Tăng cường dữ liệu (`normalized_augmented`) CHỈ áp dụng cho tập `train_idx`.
        Tập kiểm định (`val_idx`) chỉ được chuẩn hóa sạch (`normalized`, hoặc `raw`
        nếu `mode == "raw"`), tuyệt đối không nhân bản.

    Trả về:
        - `scores_df`: Bảng điểm sắp xếp tốt nhất lên đầu theo `macro_f1`, rồi `accuracy`.
        - `oof_probs`: Dict ánh xạ `tên_mô_hình -> ma trận xác suất (N, số_lớp)` mà
          mỗi dòng đều được dự đoán bởi fold chưa từng thấy mẫu đó lúc train.
    """
    classes = [str(c) for c in sorted(np.unique(labels))]
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    n_samples = len(labels)
    # Tuyệt đối không tăng cường tập validation; chỉ chuẩn hóa.
    val_mode: FeatureMode = "raw" if mode == "raw" else "normalized"

    oof_probs: dict[str, np.ndarray] = {
        name: np.zeros((n_samples, len(classes)), dtype=np.float64)
        for name in models
    }

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        # Mỗi fold có bộ sinh số ngẫu nhiên riêng nhưng cố định theo seed.
        fold_rng = np.random.default_rng(random_state + fold_idx)
        X_train, y_train = featurize_dataset(
            points[train_idx], labels[train_idx], mode=mode, rng=fold_rng
        )
        X_val, _ = featurize_dataset(
            points[val_idx], labels[val_idx], mode=val_mode
        )

        for model_name, template in models.items():
            est = _fit_estimator(template, X_train, y_train)
            fold_probs = est.predict_proba(X_val)
            # Căn chỉnh thứ tự cột xác suất của fold theo danh sách `classes` toàn cục.
            aligned = np.zeros((len(val_idx), len(classes)), dtype=np.float64)
            for col_idx, cls in enumerate(est.classes_):
                aligned[:, class_to_idx[str(cls)]] = fold_probs[:, col_idx]
            oof_probs[model_name][val_idx] = aligned

    # Tính Accuracy và Macro-F1 tổng thể từ toàn bộ dự đoán out-of-fold.
    rows: list[dict[str, object]] = []
    for model_name in models:
        probs = oof_probs[model_name]
        pred_indices = np.argmax(probs, axis=1)
        y_pred = np.array([classes[idx] for idx in pred_indices], dtype=str)
        rows.append(
            {
                "model": model_name,
                "accuracy": float(accuracy_score(labels, y_pred)),
                "macro_f1": float(
                    f1_score(
                        labels,
                        y_pred,
                        labels=classes,
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )

    # Xếp hạng sao cho dòng 0 luôn là mô hình thắng cuộc (Macro-F1 cao nhất).
    scores_df = (
        pd.DataFrame(rows, columns=["model", "accuracy", "macro_f1"])
        .sort_values(
            by=["macro_f1", "accuracy", "model"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    return scores_df, oof_probs


def _validate_cv_inputs(
    points: np.ndarray,
    labels: np.ndarray,
    source_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kiểm tra `points`, `labels` và `source_ids` không rỗng và có cùng số lượng mẫu."""
    pts_arr = _validate_points_array(points)
    labels_arr = np.asarray(labels, dtype=str)
    groups_arr = np.asarray(source_ids, dtype=str)
    if labels_arr.ndim != 1 or groups_arr.ndim != 1:
        raise ValueError("labels and source_ids must be 1D arrays.")
    if not (len(pts_arr) == len(labels_arr) == len(groups_arr)):
        raise ValueError(
            "points, labels, and source_ids must have identical lengths."
        )
    if len(pts_arr) == 0:
        raise ValueError("Cannot run grouped CV on an empty dataset.")
    return pts_arr, labels_arr, groups_arr


def run_grouped_cv(
    points: np.ndarray,
    labels: np.ndarray,
    source_ids: np.ndarray,
    mode: FeatureMode,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Chạy kiểm định chéo 5-fold theo nhóm (không rò rỉ dữ liệu) để so sánh cả 4 mô hình.

    Tham số:
        points: Mảng tọa độ `(N, 21, 3)`.
        labels: Mảng nhãn 1 chiều.
        source_ids: Mảng mã nhóm ảnh/video gốc.
        mode: Chế độ đặc trưng (`"raw"`, `"normalized"`, hoặc `"normalized_augmented"`).
        n_splits: Số fold kiểm định chéo (mặc định: 5).
        random_state: Seed cố định.

    Trả về:
        `(scores_df, oof_probs)` xếp hạng KNN, RandomForest, SVM-RBF và MLP.
    """
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unsupported feature mode: {mode!r}. Expected one of {ABLATION_MODES}")

    pts_arr, labels_arr, groups_arr = _validate_cv_inputs(points, labels, source_ids)
    splits = _make_group_splits(
        labels_arr, groups_arr, n_splits=n_splits, random_state=random_state
    )
    models = build_candidate_models(random_state=random_state)
    return _evaluate_models_on_splits(
        pts_arr, labels_arr, splits, models, mode=mode, random_state=random_state
    )


def run_ablation_cv(
    points: np.ndarray,
    labels: np.ndarray,
    source_ids: np.ndarray,
    model_name: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """So sánh 3 chế độ `raw`, `normalized`, `normalized_augmented` trên cùng 5 fold giống hệt nhau.

    Ý nghĩa khoa học:
        Giữ cố định mô hình thắng cuộc (`mlp`) và 5 fold chia nhóm, chỉ thay đổi
        bước tiền xử lý để đo chính xác mức tăng độ chính xác nhờ chuẩn hóa cổ tay
        và tăng cường dữ liệu 3D.

    Trả về:
        DataFrame gồm các cột `["mode", "model", "accuracy", "macro_f1"]`.
    """
    candidates = build_candidate_models(random_state=random_state)
    if model_name not in candidates:
        raise ValueError(
            f"Unknown model_name {model_name!r}. Expected one of {list(candidates.keys())}"
        )

    pts_arr, labels_arr, groups_arr = _validate_cv_inputs(points, labels, source_ids)
    splits = _make_group_splits(
        labels_arr, groups_arr, n_splits=n_splits, random_state=random_state
    )
    single_model = {model_name: candidates[model_name]}

    rows: list[dict[str, object]] = []
    for mode in ABLATION_MODES:
        scores_df, _ = _evaluate_models_on_splits(
            pts_arr,
            labels_arr,
            splits,
            single_model,
            mode=mode,
            random_state=random_state,
        )
        row = scores_df.iloc[0]
        rows.append(
            {
                "mode": mode,
                "model": model_name,
                "accuracy": float(row["accuracy"]),
                "macro_f1": float(row["macro_f1"]),
            }
        )
    return pd.DataFrame(rows, columns=["mode", "model", "accuracy", "macro_f1"])


def fit_full_model(
    points: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    mode: FeatureMode,
    random_state: int = 42,
) -> BaseEstimator:
    """Huấn luyện mô hình thắng cuộc trên 100% tập train để xuất ra dùng thật trên web.

    Sau khi kiểm định chéo đã chọn ra mô hình tốt nhất (`mlp`) và đo được số liệu
    trung thực, ta huấn luyện một bản cuối cùng trên toàn bộ dữ liệu hiện có để
    đạt độ chính xác cao nhất khi chạy webcam.
    """
    candidates = build_candidate_models(random_state=random_state)
    if model_name not in candidates:
        raise ValueError(
            f"Unknown model_name {model_name!r}. Expected one of {list(candidates.keys())}"
        )
    X_full, y_full = featurize_dataset(
        points,
        labels,
        mode=mode,
        rng=np.random.default_rng(random_state),
    )
    return _fit_estimator(candidates[model_name], X_full, y_full)


def compute_threshold_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    thresholds: Sequence[float] = THRESHOLDS,
) -> pd.DataFrame:
    """Đo sự đánh đổi giữa độ chính xác và tỷ lệ báo "Không chắc chắn" ở từng mức ngưỡng tin cậy.

    Giải thích dễ hiểu:
        Khi xác suất cao nhất của mô hình nhỏ hơn `threshold`, ứng dụng sẽ từ chối
        đoán bừa và hiện dấu "?" thay vì ghi nhầm chữ sai. Ngưỡng càng cao thì chữ
        được nhận càng chính xác, nhưng tỷ lệ báo "?" cũng tăng lên.

    Các cột tính cho từng ngưỡng (0.50, 0.60, 0.70, 0.80, 0.90):
        - `accepted_rate`: Tỷ lệ mẫu vượt ngưỡng được chấp nhận.
        - `abstention_rate`: Tỷ lệ mẫu bị từ chối báo "Không chắc chắn" (`1 - accepted_rate`).
        - `accepted_accuracy`: Độ chính xác tính riêng trên các mẫu được chấp nhận.
        - `overall_accuracy`: Tỷ lệ mẫu vừa đúng vừa vượt ngưỡng trên tổng số mẫu.
    """
    y_arr = np.asarray(y_true, dtype=str)
    probs_arr = np.asarray(probs, dtype=np.float64)
    classes_arr = np.asarray([str(c) for c in classes], dtype=str)

    if y_arr.ndim != 1:
        raise ValueError(f"Expected 1D y_true array, got shape {y_arr.shape}")
    if probs_arr.ndim != 2 or probs_arr.shape != (len(y_arr), len(classes_arr)):
        raise ValueError(
            f"Expected probs of shape ({len(y_arr)}, {len(classes_arr)}), got {probs_arr.shape}"
        )

    n_total = len(y_arr)
    if n_total > 0:
        confidences = np.max(probs_arr, axis=1)
        pred_labels = classes_arr[np.argmax(probs_arr, axis=1)]
        correct = pred_labels == y_arr
    else:
        confidences = np.empty((0,), dtype=np.float64)
        correct = np.empty((0,), dtype=bool)

    rows: list[dict[str, float]] = []
    for thr in thresholds:
        thr_val = float(thr)
        accepted = confidences >= thr_val
        accepted_count = int(np.sum(accepted))
        accepted_rate = float(accepted_count / n_total) if n_total > 0 else 0.0
        abstention_rate = float(1.0 - accepted_rate) if n_total > 0 else 0.0
        accepted_accuracy = (
            float(np.mean(correct[accepted])) if accepted_count > 0 else 0.0
        )
        overall_accuracy = (
            float(np.sum(correct & accepted) / n_total) if n_total > 0 else 0.0
        )
        rows.append(
            {
                "threshold": thr_val,
                "accepted_rate": accepted_rate,
                "abstention_rate": abstention_rate,
                "accepted_accuracy": accepted_accuracy,
                "overall_accuracy": overall_accuracy,
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "threshold",
            "accepted_rate",
            "abstention_rate",
            "accepted_accuracy",
            "overall_accuracy",
        ],
    )


def select_default_threshold(
    curve_df: pd.DataFrame,
    fallback: float = 0.70,
) -> float:
    """Tự động chọn ngưỡng tin cậy mặc định tối ưu từ bảng đường cong CV.

    Quy tắc:
        Trong số các ngưỡng vẫn chấp nhận tối thiểu 70% số mẫu (`accepted_rate >= 0.70`),
        chọn ngưỡng cho `accepted_accuracy` cao nhất (nếu bằng nhau thì ưu tiên ngưỡng cao hơn).
        Nếu không có ngưỡng nào đạt tỷ lệ chấp nhận 70%, lùi về `0.70`.
    """
    required = {"threshold", "accepted_rate", "accepted_accuracy"}
    missing = required - set(curve_df.columns)
    if missing:
        raise ValueError(f"curve_df missing required columns: {sorted(missing)}")

    eligible = curve_df[curve_df["accepted_rate"] >= 0.70]
    if eligible.empty:
        return float(fallback)

    best = eligible.sort_values(
        by=["accepted_accuracy", "threshold"],
        ascending=[False, False],
    ).iloc[0]
    return float(best["threshold"])


def save_model_bundle(
    bundle_path: Path,
    labels_path: Path,
    model: BaseEstimator,
    classes: list[str],
    model_name: str,
    default_threshold: float,
    cv_macro_f1: float,
) -> None:
    """Lưu gói mô hình đã huấn luyện cùng siêu dữ liệu xuống đĩa cho backend FastAPI nạp.

    Ghi ra 2 file:
        1. `bundle_path` (`models/vsl_model.joblib`): File nhị phân chứa đối tượng
           mô hình scikit-learn kèm danh sách lớp, ngưỡng mặc định và phiên bản thư viện.
        2. `labels_path` (`models/labels.json`): File JSON dễ đọc giúp người dùng
           và các script khác xem nhanh danh sách 39 lớp và điểm số mà không cần unpickle.
    """
    bundle_p = Path(bundle_path)
    labels_p = Path(labels_path)
    bundle_p.parent.mkdir(parents=True, exist_ok=True)
    labels_p.parent.mkdir(parents=True, exist_ok=True)

    classes_list = [str(c) for c in classes]
    bundle = {
        "model": model,
        "classes": classes_list,
        "feature_version": FEATURE_VERSION,
        "default_threshold": float(default_threshold),
        "model_name": str(model_name),
        "sklearn_version": sklearn.__version__,
        "cv_macro_f1": float(cv_macro_f1),
    }
    joblib.dump(bundle, bundle_p)

    labels_payload = {
        "classes": classes_list,
        "num_classes": len(classes_list),
        "feature_version": FEATURE_VERSION,
        "model_name": str(model_name),
        "default_threshold": float(default_threshold),
        "sklearn_version": sklearn.__version__,
        "cv_macro_f1": float(cv_macro_f1),
    }
    labels_p.write_text(
        json.dumps(labels_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
