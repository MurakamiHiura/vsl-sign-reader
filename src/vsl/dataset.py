"""VSL dataset discovery (YOLO & folder layouts) and landmark CSV I/O.

Big picture:
    Our project trains on two different dataset formats:
      1. Folder-per-class layout (e.g., Kaggle QIPEDC frames: `data/raw/qipedc_vsl/A/img.jpg`)
      2. YOLO detection/segmentation layout (e.g., Roboflow: `data.yaml` + `images/` + `labels/`)

    This file automatically detects which layout a folder uses, reads images
    safely (even when Windows paths contain Vietnamese accents like `Đ`, `Ă`),
    and saves/loads the extracted 3D hand landmarks to/from clean CSV files.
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

# Image file types we scan when walking through a dataset folder.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Column names for the 63 coordinates: x0, y0, z0, x1, y1, z1, ..., x20, y20, z20.
LANDMARK_COLUMNS: list[str] = [
    f"{axis}{idx}" for idx in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
]
# Full CSV header: class label, original source group ID, then all 63 landmark numbers.
CSV_COLUMNS: list[str] = ["label", "source_id", *LANDMARK_COLUMNS]
# Standard subdirectory names used in YOLO dataset exports.
_YOLO_SPLITS = ("train", "valid", "val", "test")


@dataclass(frozen=True)
class LabeledSample:
    """Represents one discovered image sample before landmark extraction.

    Attributes:
        image_path: Full path to the image file on disk.
        label: Uppercase VSL sign class (e.g. "A", "Đ", "0").
        source_id: Identifier of the original source photo/video (for grouped CV).
        bbox_norm: Optional normalized YOLO box (center_x, center_y, width, height)
            in [0, 1], or None for full-frame folder datasets.
    """

    image_path: Path
    label: str
    source_id: str
    bbox_norm: tuple[float, float, float, float] | None = None


def _normalize_label(label: str) -> str:
    """Clean whitespace and convert a class label to uppercase (e.g. ' đ ' -> 'Đ')."""
    return str(label).strip().upper()


def _parse_yolo_names(data_yaml: Path) -> dict[int, str]:
    """Read the `names` mapping from a YOLO `data.yaml` file.

    YOLO stores class names either as a list (`["A", "B", ...]`) or as a
    dictionary (`{0: "A", 1: "B", ...}`). This handles both formats and
    returns `{class_id: "UPPERCASE_LABEL"}`.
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
    """Parse one line of a YOLO `.txt` annotation file into (label, bbox).

    Supports both standard YOLO formats:
      - Detection box (5 values): `class_id cx cy width height`
      - Segmentation polygon (7+ values): `class_id x1 y1 x2 y2 ...`
        (converted to its enclosing bounding box `(cx, cy, width, height)`).

    Returns:
        `(label, (cx, cy, bw, bh))` or `None` if the line is invalid/unknown.
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    if cls_id not in class_map:
        return None

    coords = [float(val) for val in parts[1:]]
    # Standard 4-number bounding box format.
    if len(coords) == 4:
        cx, cy, bw, bh = coords
        return class_map[cls_id], (cx, cy, bw, bh)

    # Polygon segmentation format (pairs of x, y points) — compute outer box.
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
    """Find all `(images_dir, labels_dir)` folder pairs inside a YOLO dataset."""
    dirs: list[tuple[Path, Path]] = []
    # Check train/valid/val/test subfolders first.
    for split in _YOLO_SPLITS:
        images_dir = raw_dir / split / "images"
        labels_dir = raw_dir / split / "labels"
        if images_dir.is_dir():
            dirs.append((images_dir, labels_dir))

    # Also support flat layout where images/ and labels/ sit directly in raw_dir.
    direct_images = raw_dir / "images"
    direct_labels = raw_dir / "labels"
    if direct_images.is_dir():
        dirs.append((direct_images, direct_labels))
    return dirs


def _discover_yolo_samples(
    raw_dir: Path,
    allowed: set[str] | None,
) -> list[LabeledSample]:
    """Scan a YOLO dataset directory and match each image to its `.txt` label."""
    class_map = _parse_yolo_names(raw_dir / "data.yaml")
    samples: list[LabeledSample] = []

    for images_dir, labels_dir in _yolo_image_label_dirs(raw_dir):
        image_paths = sorted(
            p
            for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_paths:
            # Each image `foo.jpg` pairs with annotation file `foo.txt`.
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.is_file():
                continue

            # Read the first valid annotation line in the label file.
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
    """Scan a folder-per-class dataset (e.g., `raw_dir/A/*.jpg`, `raw_dir/B/*.jpg`)."""
    samples: list[LabeledSample] = []
    class_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    for class_dir in class_dirs:
        # The subfolder name itself is the class label.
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
    """Auto-detect dataset layout (YOLO vs. folder-per-class) and list all samples.

    How it decides:
        If `data.yaml` exists in `raw_dir`, treat it as a YOLO dataset.
        Otherwise, treat each subfolder as one sign class.

    Args:
        raw_dir: Root folder of the raw image dataset.
        allowed_labels: Optional whitelist of class names to keep.

    Returns:
        List of `LabeledSample` objects ready for auditing or landmark extraction.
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
    """Load an image file into OpenCV BGR format safely on Windows UTF-8 paths.

    Why we don't call `cv2.imread()` directly:
        On Windows, OpenCV's `cv2.imread()` fails to open files inside folders
        with Vietnamese characters like `Đ`, `Ă`, `Ơ`, `Ư`. Reading the raw file
        bytes with `np.fromfile()` and decoding with `cv2.imdecode()` works on
        all Unicode filenames.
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
    """Convert normalized YOLO `(center_x, center_y, w, h)` in [0, 1] to pixel `(x1, y1, x2, y2)`.

    Args:
        bbox_norm: Normalized center and size fractions from a YOLO label file.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        Pixel corners `(x1, y1, x2, y2)` guaranteed to have at least 1px size.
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
    """Pack one hand's `(21, 3)` landmarks into a single flat dictionary for CSV writing.

    Resulting dictionary keys:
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
    """Save a list of landmark row dictionaries to a UTF-8 CSV file.

    Creates parent folders automatically and enforces the exact column order
    defined in `CSV_COLUMNS` so every training/test CSV has the same schema.
    """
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
    """Load an extracted landmarks CSV back into NumPy arrays for training or evaluation.

    Args:
        csv_path: Path to a CSV created by `extract_landmarks.py` or `collect_landmarks.py`.

    Returns:
        A 3-tuple `(points, labels, source_ids)`:
          - `points`: float32 array of shape `(N, 21, 3)` containing 3D hand coordinates.
          - `labels`: 1D string array of length `N` (class label for each sample).
          - `source_ids`: 1D string array of length `N` (group ID for leak-free CV).
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Landmarks CSV not found: {path}")

    # keep_default_na=False prevents pandas from turning valid strings like "NA" into NaN.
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

    # Reshape the 63 flat columns back into (N, 21, 3) 3D coordinate tensors.
    points = df[LANDMARK_COLUMNS].to_numpy(dtype=np.float32).reshape(-1, NUM_LANDMARKS, 3)
    labels = df["label"].to_numpy(dtype=str)
    source_ids = df["source_id"].to_numpy(dtype=str)
    return points, labels, source_ids
