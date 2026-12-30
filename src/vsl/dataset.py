"""Quét dữ liệu ảnh VSL (hỗ trợ cả cấu trúc YOLO lẫn thư mục theo lớp) và đọc/ghi CSV điểm mốc.

Tổng quan:
    Đồ án sử dụng 2 định dạng dữ liệu đầu vào khác nhau:
      1. Thư mục theo từng lớp (ví dụ ảnh cắt từ video QIPEDC: `data/raw/qipedc_vsl/A/img.jpg`)
      2. Cấu trúc YOLO (ví dụ bộ Roboflow: `data.yaml` + `images/` + `labels/`)

    File này tự động nhận diện thư mục đang theo định dạng nào, đọc ảnh an toàn
    trên Windows kể cả khi tên thư mục có dấu tiếng Việt (`Đ`, `Ă`, `Ơ`, `Ư`),
    và lưu/nạp lại 63 tọa độ điểm mốc 3D dưới dạng file CSV gọn nhẹ.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from vsl.landmarks import NUM_LANDMARKS, strip_source_id

# Các đuôi file ảnh hợp lệ khi quét thư mục dữ liệu.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Tên 63 cột tọa độ: x0, y0, z0, x1, y1, z1, ..., x20, y20, z20.
LANDMARK_COLUMNS: list[str] = [
    f"{axis}{idx}" for idx in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
]
# Tiêu đề đầy đủ của file CSV: nhãn chữ, mã nguồn gốc, và 63 cột tọa độ 3D.
CSV_COLUMNS: list[str] = ["label", "source_id", *LANDMARK_COLUMNS]
# Tên các thư mục con chuẩn trong bộ dữ liệu YOLO.
_YOLO_SPLITS = ("train", "valid", "val", "test")


@dataclass(frozen=True)
class LabeledSample:
    """Lưu thông tin của một ảnh đã gắn nhãn trước khi đưa qua MediaPipe trích điểm mốc.

    Thuộc tính:
        image_path: Đường dẫn tới file ảnh trên ổ đĩa.
        label: Nhãn ký hiệu VSL viết hoa (ví dụ "A", "Đ", "0").
        source_id: Mã nhận diện ảnh/video gốc (dùng để chia nhóm cross-validation).
        bbox_norm: Khung bao chuẩn hóa của YOLO (cx, cy, w, h) trong [0, 1],
            hoặc None nếu là ảnh toàn khung hình từ thư mục theo lớp.
    """

    image_path: Path
    label: str
    source_id: str
    bbox_norm: tuple[float, float, float, float] | None = None


def _normalize_label(label: str) -> str:
    """Xóa khoảng trắng thừa và viết hoa nhãn lớp (ví dụ ' đ ' -> 'Đ')."""
    return str(label).strip().upper()


def _parse_yolo_names(data_yaml: Path) -> dict[int, str]:
    """Đọc bảng ánh xạ `names` trong file `data.yaml` của bộ YOLO.

    YOLO có thể lưu danh sách tên lớp dạng list (`["A", "B", ...]`) hoặc dict
    (`{0: "A", 1: "B", ...}`). Hàm này hỗ trợ cả hai và trả về `{id_lớp: "NHÃN"}`.
    """
    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = payload.get("names")
    if isinstance(names, list):
        return {idx: _normalize_label(name) for idx, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(idx): _normalize_label(name) for idx, name in names.items()}
    raise ValueError(f"Unsupported 'names' format in {data_yaml}: {type(names).__name__}")


def _parse_yolo_label_line(
    line: str, class_map: dict[int, str]
) -> tuple[str, tuple[float, float, float, float]] | None:
    """Phân tích 1 dòng trong file nhãn `.txt` của YOLO thành `(nhãn, khung_bao)`.

    Hỗ trợ cả 2 định dạng YOLO phổ biến:
      - Khung chữ nhật (5 số): `class_id cx cy width height`
      - Đa giác phân đoạn (từ 7 số trở lên): `class_id x1 y1 x2 y2 ...`
        (tự động quy đổi thành khung chữ nhật bao ngoài `(cx, cy, width, height)`).

    Trả về:
        `(nhãn, (cx, cy, bw, bh))` hoặc `None` nếu dòng bị lỗi/không hợp lệ.
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    if cls_id not in class_map:
        return None

    coords = [float(val) for val in parts[1:]]
    # Định dạng bounding box chuẩn 4 số.
    if len(coords) == 4:
        cx, cy, bw, bh = coords
        return class_map[cls_id], (cx, cy, bw, bh)

    # Định dạng đa giác (từng cặp tọa độ x, y) -> tính khung chữ nhật bao ngoài.
    if len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = (min_x + max_x) / 2.0
        cy = (min_y + max_y) / 2.0
        bw = max_x - min_x
        bh = max_y - min_y
        return class_map[cls_id], (cx, cy, bw, bh)

    return None


def _yolo_image_label_dirs(raw_dir: Path) -> list[tuple[Path, Path]]:
    """Tìm tất cả cặp thư mục `(images_dir, labels_dir)` bên trong bộ dữ liệu YOLO."""
    dirs: list[tuple[Path, Path]] = []
    # Kiểm tra các thư mục con train/valid/val/test trước.
    for split in _YOLO_SPLITS:
        images_dir = raw_dir / split / "images"
        labels_dir = raw_dir / split / "labels"
        if images_dir.is_dir():
            dirs.append((images_dir, labels_dir))

    # Hỗ trợ thêm bố cục phẳng khi images/ và labels/ nằm thẳng ở thư mục gốc.
    direct_images = raw_dir / "images"
    direct_labels = raw_dir / "labels"
    if direct_images.is_dir():
        dirs.append((direct_images, direct_labels))
    return dirs


def _discover_yolo_samples(
    raw_dir: Path,
    allowed: set[str] | None,
) -> list[LabeledSample]:
    """Quét bộ dữ liệu YOLO và ghép mỗi ảnh với file nhãn `.txt` cùng tên."""
    class_map = _parse_yolo_names(raw_dir / "data.yaml")
    samples: list[LabeledSample] = []

    for images_dir, labels_dir in _yolo_image_label_dirs(raw_dir):
        image_paths = sorted(
            p
            for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_paths:
            # Ảnh `foo.jpg` đi kèm file nhãn `foo.txt`.
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.is_file():
                continue

            # Lấy dòng nhãn hợp lệ đầu tiên trong file .txt.
            parsed: tuple[str, tuple[float, float, float, float]] | None = None
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                parsed = _parse_yolo_label_line(raw_line, class_map)
                if parsed is not None:
                    break

            if parsed is None:
                continue
            label, bbox_norm = parsed
            if allowed is not None and label not in allowed:
                continue

            samples.append(
                LabeledSample(
                    image_path=img_path,
                    label=label,
                    source_id=strip_source_id(img_path.name),
                    bbox_norm=bbox_norm,
                )
            )
    return samples


def _discover_folder_samples(
    raw_dir: Path,
    allowed: set[str] | None,
) -> list[LabeledSample]:
    """Quét bộ dữ liệu dạng thư mục theo từng lớp (ví dụ `raw_dir/A/*.jpg`, `raw_dir/B/*.jpg`)."""
    samples: list[LabeledSample] = []
    class_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    for class_dir in class_dirs:
        # Tên thư mục con chính là nhãn của lớp ký hiệu.
        label = _normalize_label(class_dir.name)
        if allowed is not None and label not in allowed:
            continue

        image_paths = sorted(
            p
            for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_paths:
            samples.append(
                LabeledSample(
                    image_path=img_path,
                    label=label,
                    source_id=strip_source_id(img_path.name),
                    bbox_norm=None,
                )
            )
    return samples


def discover_samples(
    raw_dir: Path,
    allowed_labels: Iterable[str] | None = None,
) -> list[LabeledSample]:
    """Tự động nhận diện bố cục thư mục (YOLO hay thư mục theo lớp) và liệt kê tất cả mẫu ảnh.

    Cách nhận diện:
        Nếu có file `data.yaml` ở thư mục gốc -> đọc theo định dạng YOLO.
        Ngược lại -> coi mỗi thư mục con là một lớp ký hiệu.

    Tham số:
        raw_dir: Đường dẫn thư mục chứa ảnh thô.
        allowed_labels: Tập nhãn muốn lọc giữ lại (nếu truyền vào).

    Trả về:
        Danh sách các đối tượng `LabeledSample` sẵn sàng cho kiểm tra hoặc trích xuất điểm mốc.
    """
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    allowed = (
        {_normalize_label(lbl) for lbl in allowed_labels}
        if allowed_labels is not None
        else None
    )

    if (root / "data.yaml").is_file():
        return _discover_yolo_samples(root, allowed)
    return _discover_folder_samples(root, allowed)


def read_image_bgr(image_path: Path) -> np.ndarray | None:
    """Đọc file ảnh sang mảng màu BGR của OpenCV một cách an toàn trên đường dẫn tiếng Việt Windows.

    Tại sao không gọi thẳng `cv2.imread()`:
        Trên Windows, `cv2.imread()` sẽ lỗi và trả về None khi đường dẫn chứa
        chữ tiếng Việt có dấu như `Đ`, `Ă`, `Ơ`, `Ư`. Đọc byte thô bằng
        `np.fromfile()` rồi giải mã bằng `cv2.imdecode()` chạy tốt với mọi tên file Unicode.
    """
    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    if raw_bytes.size == 0:
        return None
    return cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)


def yolo_norm_to_xyxy(
    bbox_norm: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Đổi tọa độ khung YOLO chuẩn hóa `(cx, cy, w, h)` trong [0, 1] sang tọa độ pixel `(x1, y1, x2, y2)`.

    Tham số:
        bbox_norm: Tọa độ tâm và kích thước tương đối từ file nhãn YOLO.
        width: Chiều rộng ảnh theo pixel.
        height: Chiều cao ảnh theo pixel.

    Trả về:
        Tọa độ 2 góc `(x1, y1, x2, y2)` theo pixel (đảm bảo rộng và cao ít nhất 1 px).
    """
    cx, cy, bw, bh = bbox_norm
    x1 = int(round((cx - bw / 2.0) * width))
    y1 = int(round((cy - bh / 2.0) * height))
    x2 = int(round((cx + bw / 2.0) * width))
    y2 = int(round((cy + bh / 2.0) * height))
    return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))


def landmarks_to_row(
    label: str,
    source_id: str,
    points: np.ndarray,
) -> dict[str, object]:
    """Đóng gói mảng tọa độ `(21, 3)` của 1 bàn tay thành 1 dòng dictionary phẳng để ghi CSV.

    Các khóa trả về:
        `"label"`, `"source_id"`, `"x0"`, `"y0"`, `"z0"`, ..., `"x20"`, `"y20"`, `"z20"`.
    """
    arr = np.asarray(points, dtype=np.float32)
    if arr.shape != (NUM_LANDMARKS, 3):
        raise ValueError(f"Expected shape ({NUM_LANDMARKS}, 3), got {arr.shape}")

    row: dict[str, object] = {"label": label, "source_id": source_id}
    flat = arr.reshape(-1)
    for col, val in zip(LANDMARK_COLUMNS, flat, strict=True):
        row[col] = float(val)
    return row


def save_landmarks_csv(rows: list[dict], out_csv: Path) -> None:
    """Ghi danh sách dòng điểm mốc ra file CSV mã hóa UTF-8 theo đúng thứ tự cột chuẩn `CSV_COLUMNS`."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            missing = [col for col in CSV_COLUMNS if col not in row]
            if missing:
                raise ValueError(f"Row is missing required CSV columns: {missing[:5]}")
            writer.writerow({col: row[col] for col in CSV_COLUMNS})


def load_landmarks_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đọc file CSV điểm mốc thành các mảng NumPy phục vụ huấn luyện hoặc đánh giá.

    Tham số:
        csv_path: Đường dẫn tới file CSV do `extract_landmarks.py` hoặc `collect_landmarks.py` tạo ra.

    Trả về:
        Bộ 3 mảng `(points, labels, source_ids)`:
          - `points`: mảng float32 kích thước `(N, 21, 3)` chứa tọa độ 3D của N bàn tay.
          - `labels`: mảng chuỗi 1 chiều dài `N` (nhãn ký hiệu).
          - `source_ids`: mảng chuỗi 1 chiều dài `N` (mã nhóm chống rò rỉ dữ liệu).
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Landmarks CSV not found: {path}")

    # keep_default_na=False ngăn pandas biến nhầm các chuỗi hợp lệ như "NA" thành NaN.
    df = pd.read_csv(
        path,
        dtype={"label": str, "source_id": str},
        keep_default_na=False,
    )
    missing = [col for col in CSV_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Landmarks CSV missing required columns: {missing[:5]}")

    if df.empty:
        return (
            np.empty((0, NUM_LANDMARKS, 3), dtype=np.float32),
            np.empty((0,), dtype=str),
            np.empty((0,), dtype=str),
        )

    # Định hình lại 63 cột phẳng thành mảng 3D kích thước (N, 21, 3).
    points = df[LANDMARK_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3)
    labels = df["label"].to_numpy(dtype=str)
    source_ids = df["source_id"].to_numpy(dtype=str)
    return points, labels, source_ids
