"""Chuẩn hóa tọa độ 3D bàn tay, tăng cường dữ liệu (augmentation) và tách mã nguồn ảnh.

Tổng quan:
    MediaPipe nhận diện một bàn tay thành 21 điểm khớp 3D (cổ tay, đốt ngón tay,
    đầu ngón tay), mỗi điểm gồm 3 tọa độ (x, y, z) tính theo đơn vị mét.
    File này xử lý 21x3 điểm đó để mô hình học máy nhận diện đúng dáng tay dù
    bàn tay to hay nhỏ, đặt ở đâu trong khung hình, tay trái hay tay phải, hay
    cổ tay hơi nghiêng.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# MediaPipe luôn trả về 21 khớp tay, mỗi khớp có 3 tọa độ (x, y, z).
# Duỗi phẳng 21 * 3 ta thu được vector đặc trưng 63 số đưa vào mô hình phân loại.
NUM_LANDMARKS = 21
FEATURE_DIM = 63

# Ngưỡng bảo vệ để loại bỏ các mẫu lỗi khi cả 21 điểm bị trùng nhau tại 0.
_MIN_SCALE = 1e-6

# Roboflow xuất ảnh đã nhân bản với tên kiểu "A_12_jpg.rf.abc123.jpg".
# Biểu thức chính quy này cắt bỏ phần ".rf.<hash>" để các bản sao của cùng một
# ảnh gốc có chung source_id, tránh lọt dữ liệu giữa tập train và tập validation.
_ROBOFLOW_SUFFIX_RE = re.compile(
    r"(?:_(?:jpg|jpeg|png))?\.rf\.[A-Za-z0-9]+(?:\.[^.]+)?$",
    re.IGNORECASE,
)


def _validate_points(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Kiểm tra và chuyển đổi dữ liệu điểm mốc thành mảng float32 kích thước (21, 3).

    Hàm này kiểm tra 3 điều kiện:
        1. Dữ liệu đầu vào ép được sang kiểu số thực float32.
        2. Kích thước đúng chuẩn (21, 3) — 21 điểm khớp, mỗi điểm 3 tọa độ.
        3. Không chứa giá trị NaN hoặc vô cực (Inf).

    Raises:
        ValueError: Nếu vi phạm bất kỳ điều kiện nào ở trên.
    """
    try:
        arr = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected numeric landmarks of shape ({NUM_LANDMARKS}, 3)"
        ) from exc

    if arr.shape != (NUM_LANDMARKS, 3):
        raise ValueError(
            f"Expected landmarks of shape ({NUM_LANDMARKS}, 3), got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Landmarks must contain only finite values (no NaN or Inf)")
    return arr


def normalize_landmarks(
    points: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Chuẩn hóa dáng tay 21x3 để không phụ thuộc vị trí và kích thước, trả về vector 63 số.

    Tại sao cần bước này:
        Bàn tay người lớn đặt gần camera và bàn tay nhỏ đặt xa camera có tọa độ
        thô rất khác nhau dù cùng làm một chữ cái.

    Cách hoạt động:
        1. Lấy tất cả 21 điểm trừ đi điểm 0 (cổ tay) để đưa cổ tay về gốc (0, 0, 0).
           Nhờ đó vị trí tay trong khung hình không còn ảnh hưởng.
        2. Tính khoảng cách 3D (chuẩn L2) xa nhất từ cổ tay tới các khớp còn lại.
        3. Chia toàn bộ tọa độ cho khoảng cách lớn nhất đó để kích thước bàn tay
           luôn nằm gọn trong bán kính 1. Nhờ đó tay to hay tay nhỏ đều giống nhau.
        4. Duỗi phẳng mảng (21, 3) thành vector 1 chiều gồm 63 số cho scikit-learn.

    Tham số:
        points: 21x3 điểm mốc thế giới thực (hand_world_landmarks) theo đơn vị mét.

    Trả về:
        Mảng numpy 1 chiều kiểu float32 có kích thước (63,).
    """
    arr = _validate_points(points)
    # Bước 1: Dời gốc tọa độ về khớp cổ tay (arr[0]).
    centered = arr - arr[0]
    # Bước 2: Tìm khoảng cách Euclid lớn nhất từ cổ tay tới các khớp khác.
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if not np.isfinite(scale) or scale < _MIN_SCALE:
        raise ValueError(f"Degenerate landmark scale: {scale}")
    # Bước 3 & 4: Chia tỷ lệ về đơn vị chuẩn và duỗi thành vector 63 chiều.
    normalized = centered / np.float32(scale)
    return normalized.astype(np.float32, copy=False).reshape(FEATURE_DIM)


def raw_landmarks_vector(
    points: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Duỗi phẳng 21x3 điểm mốc thành vector 63 số mà KHÔNG chuẩn hóa.

    Mục đích:
        Dùng làm mốc đối chiếu trong thí nghiệm ablation ("raw" so với "normalized"
        và "normalized_augmented") để chứng minh bằng số liệu rằng bước chuẩn hóa
        cổ tay + tỷ lệ giúp tăng độ chính xác.

    Tham số:
        points: 21x3 tọa độ bàn tay.

    Trả về:
        Mảng numpy 1 chiều float32 kích thước (63,).
    """
    arr = _validate_points(points)
    return arr.reshape(FEATURE_DIM).copy()


def augment_landmarks(
    points: np.ndarray,
    rng: np.random.Generator,
    num_jitter: int = 2,
    max_angle_deg: float = 15.0,
    jitter_std: float = 0.015,
) -> list[np.ndarray]:
    """Tạo các biến thể thực tế từ 1 mẫu bàn tay để tăng cường tập huấn luyện.

    Tại sao cần bước này:
        Ngoài đời người dùng có thể giơ tay trái hoặc tay phải, hơi nghiêng cổ tay,
        và webcam luôn có nhiễu nhẹ. Sinh thêm biến thể (CHỈ áp dụng trong fold train,
        tuyệt đối không dùng trên tập validation/test) giúp mô hình nhận diện tốt
        hơn khi chạy webcam thật.

    Mặc định từ 1 mẫu gốc sẽ sinh ra 4 biến thể:
        1. Dáng tay gốc giữ nguyên.
        2. Lật ngang theo trục X (x -> -x quanh cổ tay) để học đối xứng tay trái/phải.
        3..N. Xoay nhẹ trong mặt phẳng trong khoảng [-max_angle_deg, +max_angle_deg]
           kèm nhiễu Gaussian tỷ lệ theo kích thước bàn tay (giữ nguyên cổ tay = 0 nhiễu).

    Tham số:
        points: Mảng tọa độ (21, 3) của 1 bàn tay.
        rng: Bộ sinh số ngẫu nhiên có seed cố định để tái lập kết quả.
        num_jitter: Số bản xoay + thêm nhiễu cần tạo (mặc định: 2).
        max_angle_deg: Góc xoay tối đa theo độ (mặc định: 15.0 độ).
        jitter_std: Độ mạnh nhiễu theo tỷ lệ kích thước tay (mặc định: 1.5%).

    Trả về:
        Danh sách các mảng float32 kích thước (21, 3) (tổng cộng 2 + num_jitter mẫu).
    """
    if num_jitter < 0:
        raise ValueError(f"num_jitter must be non-negative, got {num_jitter}")

    arr = _validate_points(points)
    origin = arr[0].copy()
    centered = arr - origin
    hand_scale = float(np.max(np.linalg.norm(centered, axis=1)))

    # Biến thể 1: Giữ nguyên mẫu gốc.
    variants: list[np.ndarray] = [arr.copy()]

    # Biến thể 2: Lật gương ngang quanh cổ tay (giả lập tay còn lại).
    mirrored = centered.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    variants.append((mirrored + origin).astype(np.float32, copy=False))

    # Biến thể 3 trở đi: Xoay 2D quanh trục Z và thêm nhiễu cảm biến nhẹ.
    for _ in range(num_jitter):
        angle_rad = float(np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg)))
        cos_a = float(np.cos(angle_rad))
        sin_a = float(np.sin(angle_rad))
        rot_2d = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

        rotated = centered.copy()
        # Nhân tọa độ (x, y) với ma trận xoay 2x2.
        rotated[:, :2] = rotated[:, :2] @ rot_2d.T
        if hand_scale > 0.0:
            # Tỷ lệ nhiễu theo kích thước tay để hoạt động đồng nhất ở mọi đơn vị đo.
            noise = rng.normal(
                0.0, jitter_std * hand_scale, size=rotated.shape
            ).astype(np.float32)
        else:
            noise = np.zeros_like(rotated)
        # Giữ khớp cổ tay cố định, không cộng nhiễu.
        noise[0] = 0.0
        variants.append((rotated + noise + origin).astype(np.float32, copy=False))

    return variants


def strip_source_id(filename: str) -> str:
    """Tách mã nhận diện ảnh gốc từ tên file để chống rò rỉ dữ liệu (data leakage).

    Ví dụ:
        "hand_01_jpg.rf.9a8b7c6d.jpg" -> "hand_01"
        "A_001.jpg"                   -> "A_001"

    Tại sao quan trọng:
        Roboflow tạo nhiều ảnh tăng cường từ cùng một tấm ảnh gốc. Khi tất cả
        chúng có chung source_id, StratifiedGroupKFold sẽ gom chúng vào cùng 1 fold
        để tập kiểm thử không bao giờ "nhìn trộm" bản sao của ảnh đã train.
    """
    name = Path(filename.replace("\\", "/")).name
    if _ROBOFLOW_SUFFIX_RE.search(name):
        return _ROBOFLOW_SUFFIX_RE.sub("", name)
    return Path(name).stem


def square_pad_crop(
    image: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    margin: float = 0.20,
) -> np.ndarray:
    """Cắt vùng bàn tay theo khung bao (bbox) kèm lề mở rộng rồi đệm viền đen thành hình vuông 1:1.

    Tại sao cần bước này:
        Bộ dữ liệu YOLO gắn khung chữ nhật khá sát bàn tay. MediaPipe bắt tay
        chính xác hơn nhiều khi có thêm khoảng thở 20% xung quanh các ngón tay và
        ảnh được đệm vuông thay vì kéo giãn làm méo tỷ lệ ngón.

    Tham số:
        image: Ảnh OpenCV dạng mảng numpy 2D (xám) hoặc 3D (màu).
        bbox_xyxy: Tọa độ khung bao (x1, y1, x2, y2) theo pixel.
        margin: Tỷ lệ mở rộng viền mỗi cạnh (0.20 = mở rộng 20%).

    Trả về:
        Ảnh hình vuông đã cắt vùng tay và đệm viền đen (số 0) ở cạnh ngắn hơn.
    """
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("image must be a 2D or 3D numpy array")
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("image must be non-empty")
    if margin < 0:
        raise ValueError(f"margin must be non-negative, got {margin}")

    x1, y1, x2, y2 = (int(v) for v in bbox_xyxy)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid bbox_xyxy: {bbox_xyxy}")
    if min(x2, width) <= max(x1, 0) or min(y2, height) <= max(y1, 0):
        raise ValueError(
            f"bbox_xyxy {bbox_xyxy} is outside image bounds {(width, height)}"
        )

    # Mở rộng khung bao thêm `margin` ở cả 4 phía, chặn lại không vượt quá mép ảnh.
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(round(bw * margin))
    pad_y = int(round(bh * margin))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(width, x2 + pad_x)
    cy2 = min(height, y2 + pad_y)

    # Cắt vùng bàn tay và dán vào chính giữa một khung nền đen hình vuông.
    crop = image[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)

    out_shape = (side, side) if image.ndim == 2 else (side, side, image.shape[2])
    canvas = np.zeros(out_shape, dtype=image.dtype)
    top = (side - ch) // 2
    left = (side - cw) // 2
    canvas[top : top + ch, left : left + cw] = crop
    return canvas
