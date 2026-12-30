"""Đánh giá mô hình VSL đã huấn luyện trên tập kiểm thử độc lập quay từ webcam laptop.

Tổng quan:
    Điểm kiểm định chéo (CV) đo chất lượng trên bộ dữ liệu công khai, nhưng ánh sáng,
    góc camera và bàn tay thật ngoài đời khó hơn nhiều (chênh lệch miền dữ liệu).
    Sau khi tự quay tập kiểm thử riêng bằng `scripts/collect_landmarks.py`, script
    này chấm điểm file `models/vsl_model.joblib` đã đóng băng và xuất ra:
      - `reports/laptop_evaluation_summary.json` (Accuracy, Macro-F1, độ trễ, top 5 cặp hay nhầm)
      - `reports/laptop_confusion_matrix.png` (ma trận nhầm lẫn trực quan)
      - `reports/laptop_threshold_curve.csv` (đường cong ngưỡng tin cậy)
      - `reports/laptop_ablation_comparison.csv` (so sánh `raw`, `normalized`, `normalized_augmented`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import joblib
import matplotlib

# Dùng backend không cần giao diện đồ họa để xuất PNG ổn định.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.dataset import load_landmarks_csv
from vsl.landmarks import normalize_landmarks, raw_landmarks_vector
from vsl.modeling import ABLATION_MODES, THRESHOLDS, compute_threshold_curve

# Giới hạn đo tốc độ suy luận trên tối đa 100 mẫu đầu cho nhanh gọn.
_BENCHMARK_LIMIT = 100


def _align_probabilities(
    probs: np.ndarray,
    model_classes: np.ndarray,
    target_classes: list[str],
) -> np.ndarray:
    """Sắp xếp lại các cột xác suất từ `predict_proba` cho khớp đúng thứ tự `target_classes`."""
    class_to_idx = {cls: idx for idx, cls in enumerate(target_classes)}
    aligned = np.zeros((len(probs), len(target_classes)), dtype=np.float64)
    for col_idx, raw_cls in enumerate(model_classes):
        cls_name = str(raw_cls)
        if cls_name in class_to_idx:
            aligned[:, class_to_idx[cls_name]] = probs[:, col_idx]
    return aligned


def _top_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    limit: int = 5,
) -> list[dict[str, object]]:
    """Thống kê các cặp `(chữ_thật -> chữ_đoán_nhầm)` xuất hiện nhiều nhất để phân tích lỗi."""
    counts: Counter[tuple[str, str]] = Counter()
    for true_lbl, pred_lbl in zip(y_true, y_pred, strict=True):
        t_str = str(true_lbl)
        p_str = str(pred_lbl)
        if t_str != p_str:
            counts[(t_str, p_str)] += 1

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    return [
        {"true": pair[0], "predicted": pair[1], "count": int(cnt)}
        for pair, cnt in ranked[:limit]
    ]


def _benchmark_mean_inference_ms(model: object, points: np.ndarray) -> float:
    """Đo thời gian suy luận trung bình (chuẩn hóa + predict_proba) trên mỗi bàn tay (ms)."""
    sample_points = points[: min(len(points), _BENCHMARK_LIMIT)]
    if len(sample_points) == 0:
        return 0.0

    start = time.perf_counter()
    for pt in sample_points:
        vec = normalize_landmarks(pt).reshape(1, -1)
        model.predict_proba(vec)  # type: ignore[attr-defined]
    elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
    return float(elapsed_ms / len(sample_points))


def _save_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    out_path: Path,
    title: str,
) -> None:
    """Vẽ và lưu ảnh ma trận nhầm lẫn (Confusion Matrix) dạng bản đồ nhiệt màu xanh dương.

    Hàng = nhãn thật, Cột = nhãn mô hình đoán. Màu xanh đậm nằm trên đường chéo
    chính nghĩa là đoán đúng; các ô lệch khỏi đường chéo thể hiện lỗi nhầm lẫn.
    """
    n_classes = len(labels)
    fig_size = max(6.0, min(14.0, n_classes * 0.55 + 2.5))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.88))

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(n_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    tick_font = 8 if n_classes > 15 else 10
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=tick_font)
    ax.set_yticklabels(labels, fontsize=tick_font)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_title(title, fontsize=12)

    if n_classes <= 30:
        threshold = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0.5
        cell_font = 7 if n_classes > 18 else 9
        for row_idx in range(n_classes):
            for col_idx in range(n_classes):
                val = int(cm[row_idx, col_idx])
                if val > 0 or n_classes <= 12:
                    color = "white" if val > threshold else "#1f2937"
                    ax.text(
                        col_idx,
                        row_idx,
                        str(val),
                        ha="center",
                        va="center",
                        color=color,
                        fontsize=cell_font,
                    )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _evaluate_ablation_bundle(
    points: np.ndarray,
    y_true: np.ndarray,
    ablation_bundle_path: Path,
    out_csv: Path,
) -> tuple[bool, pd.DataFrame | None]:
    """Chấm điểm cả 3 mô hình ablation (`raw`, `normalized`, `normalized_augmented`) trên tập test độc lập."""
    if not ablation_bundle_path.is_file():
        return False, None

    payload = joblib.load(ablation_bundle_path)
    model_name = str(payload["model_name"])
    ablation_classes = sorted(str(c) for c in payload["classes"])
    models_map = payload["models"]

    X_raw = np.stack([raw_landmarks_vector(pt) for pt in points]).astype(np.float32, copy=False)
    X_norm = np.stack([normalize_landmarks(pt) for pt in points]).astype(np.float32, copy=False)

    rows: list[dict[str, object]] = []
    for mode in ABLATION_MODES:
        if mode not in models_map:
            continue
        est = models_map[mode]
        X_mode = X_raw if mode == "raw" else X_norm
        aligned = _align_probabilities(est.predict_proba(X_mode), est.classes_, ablation_classes)
        y_pred = np.asarray(
            [ablation_classes[idx] for idx in np.argmax(aligned, axis=1)],
            dtype=str,
        )
        rows.append(
            {
                "mode": mode,
                "model": model_name,
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "macro_f1": float(
                    f1_score(
                        y_true,
                        y_pred,
                        labels=ablation_classes,
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
        )

    ablation_df = pd.DataFrame(rows, columns=["mode", "model", "accuracy", "macro_f1"])
    ablation_df.to_csv(out_csv, index=False)
    return True, ablation_df


def evaluate_held_out(
    test_csv: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, object]:
    """Chạy trọn bộ đánh giá độc lập và xuất file JSON tóm tắt, các bảng CSV và ảnh Confusion Matrix.

    Tham số:
        test_csv: File CSV điểm mốc tự quay riêng trên laptop.
        models_dir: Thư mục chứa `vsl_model.joblib` (và `ablation_models.joblib` nếu có).
        reports_dir: Thư mục xuất báo cáo kết quả.

    Trả về:
        Dictionary chứa đầy đủ chỉ số đánh giá (giống nội dung ghi vào file JSON).
    """
    points, y_true, source_ids = load_landmarks_csv(test_csv)
    if len(points) == 0:
        raise ValueError(f"No held-out samples found in {test_csv}")

    models_path = Path(models_dir)
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    bundle_path = models_path / "vsl_model.joblib"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Primary model bundle not found: {bundle_path}")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    sorted_classes = sorted(str(c) for c in bundle["classes"])
    model_name = str(bundle.get("model_name", type(model).__name__))
    feature_version = str(bundle.get("feature_version", ""))
    default_threshold = float(bundle.get("default_threshold", 0.70))
    sklearn_version = str(bundle.get("sklearn_version", ""))
    cv_macro_f1 = float(bundle.get("cv_macro_f1", 0.0))

    # Chuẩn hóa từng mẫu test rồi lấy xác suất dự đoán cho toàn bộ các lớp.
    X_test = np.stack([normalize_landmarks(pt) for pt in points]).astype(np.float32, copy=False)
    aligned_probs = _align_probabilities(
        model.predict_proba(X_test),
        model.classes_,
        sorted_classes,
    )
    y_pred = np.asarray(
        [sorted_classes[idx] for idx in np.argmax(aligned_probs, axis=1)],
        dtype=str,
    )

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=sorted_classes,
            average="macro",
            zero_division=0,
        )
    )
    per_class_scores = f1_score(
        y_true,
        y_pred,
        labels=sorted_classes,
        average=None,
        zero_division=0,
    )
    per_class_f1 = {
        cls: float(score)
        for cls, score in zip(sorted_classes, per_class_scores, strict=True)
    }
    confused_pairs = _top_confused_pairs(y_true, y_pred, limit=5)
    mean_inference_ms = _benchmark_mean_inference_ms(model, points)

    threshold_csv = reports_path / "laptop_threshold_curve.csv"
    threshold_df = compute_threshold_curve(
        y_true,
        aligned_probs,
        sorted_classes,
        thresholds=THRESHOLDS,
    )
    threshold_df.to_csv(threshold_csv, index=False)

    ablation_csv = reports_path / "laptop_ablation_comparison.csv"
    ablation_evaluated, ablation_df = _evaluate_ablation_bundle(
        points,
        y_true,
        models_path / "ablation_models.joblib",
        ablation_csv,
    )

    cm_labels = sorted(set(sorted_classes) | {str(lbl) for lbl in y_true})
    cm = confusion_matrix(y_true, y_pred, labels=cm_labels)
    cm_png = reports_path / "laptop_confusion_matrix.png"
    _save_confusion_matrix(
        cm,
        cm_labels,
        cm_png,
        title=(
            f"VSL Held-Out Confusion Matrix — {model_name}\n"
            f"n={len(y_true)}, Acc={accuracy:.3f}, Macro-F1={macro_f1:.3f}"
        ),
    )

    summary_json = reports_path / "laptop_evaluation_summary.json"
    summary: dict[str, object] = {
        "model_name": model_name,
        "feature_version": feature_version,
        "default_threshold": default_threshold,
        "sklearn_version": sklearn_version,
        "cv_macro_f1": cv_macro_f1,
        "n_test_samples": int(len(y_true)),
        "n_test_groups": int(len(np.unique(source_ids))),
        "classes": sorted_classes,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "top5_confused_pairs": confused_pairs,
        "mean_inference_ms": mean_inference_ms,
        "ablation_evaluated": ablation_evaluated,
        "artifacts": {
            "summary_json": str(summary_json),
            "confusion_matrix_png": str(cm_png),
            "threshold_curve_csv": str(threshold_csv),
            "ablation_comparison_csv": str(ablation_csv) if ablation_evaluated else None,
        },
    }
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Held-out Evaluation — {model_name} (n={len(y_true)} samples)")
    print(f"  Accuracy:          {accuracy:.4f}")
    print(f"  Macro-F1:          {macro_f1:.4f}")
    print(f"  Mean inference ms: {mean_inference_ms:.3f} ms/sample")
    if confused_pairs:
        print("  Top confused pairs:")
        for pair in confused_pairs:
            print(f"    {pair['true']} -> {pair['predicted']}: {pair['count']}")
    else:
        print("  Top confused pairs: none")
    if ablation_df is not None:
        print("\nHeld-out Ablation Comparison:")
        print(ablation_df.to_string(index=False))
    print("\nHeld-out Threshold Curve:")
    print(threshold_df.to_string(index=False))
    print(f"\nSaved evaluation reports to {reports_path}.")

    return summary


def main() -> None:
    """Điểm vào dòng lệnh (`python scripts/evaluate.py --test-csv ...`)."""
    parser = argparse.ArgumentParser(
        description="Evaluate trained VSL model bundles on a held-out laptop test CSV."
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=Path("data/test/laptop_test_landmarks.csv"),
        help="Path to held-out laptop test landmarks CSV.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory containing vsl_model.joblib and optional ablation_models.joblib.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Directory where evaluation JSON, CSVs, and confusion matrix PNG are saved.",
    )
    args = parser.parse_args()

    evaluate_held_out(
        test_csv=args.test_csv,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
    )


if __name__ == "__main__":
    main()
