"""Lớp bọc MediaPipe HandLandmarker để trích xuất 21 điểm mốc 3D theo đơn vị mét.

Tổng quan:
    MediaPipe là thư viện theo dõi bàn tay đã được Google huấn luyện sẵn. Khi đưa
    vào bất kỳ ảnh bàn tay nào, MediaPipe tìm ra 21 khớp tay 3D (`hand_world_landmarks`,
    đơn vị mét). Module này đóng gói MediaPipe thành lớp Python gọn gàng, dùng cho:
      - `scripts/extract_landmarks.py` (trích xuất dữ liệu huấn luyện)
      - `scripts/collect_landmarks.py` (quay tập kiểm thử bằng webcam laptop)
      - `app/main.py` (API `POST /predict-image` khi người dùng tải ảnh lên)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from vsl.landmarks import NUM_LANDMARKS

# Xuất lại module `vision` để các bài kiểm thử (unit test) có thể giả lập `HandLandmarker`.
from mediapipe.tasks.python import vision  # noqa: F401


class HandWorldExtractor:
    """Lớp hỗ trợ `with ... as ...` để trích xuất mảng float32 `(21, 3)` điểm mốc 3D bàn tay.

    Cách dùng:
        with HandWorldExtractor(Path("static/models/hand_landmarker.task")) as ext:
            points = ext.extract_from_bgr(bgr_image)  # trả về mảng (21, 3) hoặc None

    Dùng khối `with` đảm bảo bộ nhớ C++ của MediaPipe được giải phóng sạch sau khi xong.
    """

    def __init__(
        self,
        model_path: Path,
        min_hand_detection_confidence: float = 0.5,
        num_hands: int = 1,
    ) -> None:
        """Nạp file trọng số `.task` của MediaPipe vào bộ nhớ.

        Tham số:
            model_path: Đường dẫn tới `hand_landmarker.task` (tải bằng `setup_assets.py`).
            min_hand_detection_confidence: Độ tin cậy tối thiểu (0..1) để công nhận có bàn tay.
            num_hands: Số bàn tay tối đa phát hiện trong mỗi ảnh (chữ cái VSL dùng 1 tay).
        """
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"HandLandmarker model not found: {path}")

        # Nạp bằng mảng byte (buffer) thay vì truyền chuỗi đường dẫn để thư mục
        # Windows có dấu tiếng Việt không bao giờ làm lỗi thư viện C++ bên dưới.
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=path.read_bytes()),
            running_mode=RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
        )
        self._landmarker: HandLandmarker | None = vision.HandLandmarker.create_from_options(
            options
        )

    def __enter__(self) -> HandWorldExtractor:
        """Vào khối `with` và trả về chính đối tượng extractor này."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Thoát khối `with` và tự động đóng tài nguyên MediaPipe."""
        self.close()

    def close(self) -> None:
        """Giải phóng tài nguyên C++ của MediaPipe HandLandmarker một cách an toàn."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def extract_from_bgr(self, bgr_image: np.ndarray) -> np.ndarray | None:
        """Phát hiện 1 bàn tay trong ảnh màu BGR của OpenCV và trả về tọa độ 3D `(21, 3)`.

        Các bước xử lý:
            1. Kiểm tra ảnh đầu vào có đúng kích thước 3 chiều `(cao, rộng, 3)`.
            2. Đổi hệ màu từ BGR (OpenCV) sang RGB (MediaPipe).
            3. Chạy `HandLandmarker.detect()` để tìm bàn tay.
            4. Lấy 21 điểm `hand_world_landmarks` (đơn vị mét) của bàn tay đầu tiên.

        Tham số:
            bgr_image: Ảnh màu OpenCV kiểu uint8 kích thước `(H, W, 3)`.

        Trả về:
            Mảng numpy float32 kích thước `(21, 3)` nếu tìm thấy bàn tay hợp lệ,
            hoặc `None` nếu không phát hiện được bàn tay.
        """
        if self._landmarker is None:
            raise RuntimeError("HandWorldExtractor is closed")
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
            or bgr_image.size == 0
        ):
            raise ValueError("Expected non-empty BGR image with shape (H, W, 3)")

        # OpenCV lưu thứ tự kênh màu Xanh dương-Xanh lá-Đỏ (BGR); MediaPipe cần RGB.
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_world_landmarks:
            return None

        # Lấy bàn tay chính đầu tiên và kiểm tra đủ 21 khớp số hữu hạn.
        world_landmarks = result.hand_world_landmarks[0]
        if len(world_landmarks) != NUM_LANDMARKS:
            return None

        arr = np.array(
            [[lm.x, lm.y, lm.z] for lm in world_landmarks],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(arr)):
            return None
        return arr
