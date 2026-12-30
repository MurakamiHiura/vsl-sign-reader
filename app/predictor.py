"""Bộ nạp gói mô hình đã huấn luyện và chạy dự đoán ký hiệu từ tọa độ bàn tay.

Tổng quan:
    Khi server FastAPI khởi động, nó nạp file `models/vsl_model.joblib` đúng 1 lần
    vào đối tượng `VSLPredictor`. Mỗi khi trình duyệt gửi 21x3 điểm mốc lên
    `POST /predict`, `VSLPredictor.predict_landmarks()` chuẩn hóa tọa độ theo đúng
    công thức lúc train, gọi mô hình MLP tính xác suất cho cả 39 lớp, kiểm tra
    ngưỡng tin cậy rồi trả về Top-3 dự đoán cùng thời gian xử lý.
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

# Đảm bảo import được `src/vsl` khi chạy trực tiếp backend.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app.schemas import PredictResponse, TopPrediction
from vsl.landmarks import normalize_landmarks


def _validate_threshold(value: float) -> float:
    """Kiểm tra ngưỡng tin cậy phải là số thực hữu hạn nằm trong khoảng [0.0, 1.0]."""
    thr = float(value)
    if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
        raise ValueError(f"threshold must be finite and in [0.0, 1.0], got {value}")
    return thr


class VSLPredictor:
    """Lớp giữ mô hình scikit-learn đã nạp và thực hiện suy luận cho từng bàn tay."""

    def __init__(
        self,
        model: Any,
        classes: Sequence[str],
        model_name: str,
        default_threshold: float = 0.70,
        feature_version: str = "world_wrist_l2_v1",
    ) -> None:
        """Khởi tạo bộ dự đoán từ một mô hình scikit-learn đã train và siêu dữ liệu đi kèm.

        Tham số:
            model: Mô hình đã huấn luyện có phương thức `predict_proba(X)`.
            classes: Danh sách nhãn các lớp theo thứ tự (39 chữ cái và chữ số VSL).
            model_name: Tên kiến trúc thắng cuộc (ví dụ `"mlp"`).
            default_threshold: Ngưỡng tin cậy mặc định chọn từ kiểm định chéo.
            feature_version: Mã phiên bản thuật toán chuẩn hóa đặc trưng.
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
        """Nạp file gói mô hình `.joblib` từ ổ đĩa và tạo đối tượng `VSLPredictor`.

        Tham số:
            model_path: Đường dẫn tới `models/vsl_model.joblib` do `scripts/train.py` xuất ra.

        Trả về:
            Đối tượng `VSLPredictor` sẵn sàng nhận yêu cầu dự đoán.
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
        """Dự đoán ký hiệu VSL từ 21x3 tọa độ bàn tay.

        Các bước xử lý:
            1. Xác định `threshold` (dùng giá trị thanh trượt nếu truyền lên, không thì dùng mặc định).
            2. Chuẩn hóa 21x3 điểm mốc (dời gốc cổ tay + chia khoảng cách L2 -> vector 63 số).
            3. Gọi `model.predict_proba()` để lấy xác suất dự đoán cho cả 39 lớp.
            4. Sắp xếp giảm dần theo xác suất và trích lấy Top-3.
            5. Nếu `top_conf < effective_threshold`, đánh dấu `uncertain=True` và đặt
               `letter=None` để tránh ứng dụng tự ghép chữ sai khi độ tin cậy thấp.

        Tham số:
            landmarks: 21x3 tọa độ thế giới thực của bàn tay (mét).
            threshold: Ngưỡng tin cậy ghi đè trong [0.0, 1.0] (tùy chọn).

        Trả về:
            `PredictResponse` gồm chữ dự đoán, độ tin cậy, Top-3 và độ trễ (ms).
        """
        effective_threshold = (
            self.default_threshold
            if threshold is None
            else _validate_threshold(threshold)
        )

        start = time.perf_counter()
        # Đổi kích thước (63,) -> (1, 63) vì scikit-learn yêu cầu ma trận 2 chiều.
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

        # Ghép từng nhãn lớp với xác suất tương ứng.
        scores_by_class: dict[str, float] = {cls_name: 0.0 for cls_name in self.classes}
        for cls_name, prob in zip(model_classes, probs, strict=True):
            scores_by_class[cls_name] = float(prob)

        # Xếp hạng theo xác suất giảm dần (nếu bằng nhau thì xếp theo thứ tự bảng chữ cái).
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

        # Cổng lọc độ tin cậy: ẩn chữ dự đoán khi mô hình chưa đủ chắc chắn.
        uncertain = top_conf < effective_threshold
        return PredictResponse(
            letter=None if uncertain else top_letter,
            uncertain=uncertain,
            confidence=float(top_conf),
            threshold=float(effective_threshold),
            top3=top3,
            latency_ms=float(latency_ms),
        )
