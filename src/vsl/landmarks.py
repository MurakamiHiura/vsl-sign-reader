"""Canonical 3D world-landmark normalization, augmentation, and source ID helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

NUM_LANDMARKS = 21
FEATURE_DIM = 63
_MIN_SCALE = 1e-6
_ROBOFLOW_SUFFIX_RE = re.compile(
    r"(?:_(?:jpg|jpeg|png))?\.rf\.[A-Za-z0-9]+(?:\.[^.]+)?$",
    re.IGNORECASE,
)


def _validate_points(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Convert landmark points to a finite float32 array of shape (21, 3)."""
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
    """Translate landmarks to the wrist origin and divide by max L2 distance."""
    arr = _validate_points(points)
    centered = arr - arr[0]
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if not np.isfinite(scale) or scale < _MIN_SCALE:
        raise ValueError(f"Degenerate landmark scale: {scale}")
    normalized = centered / np.float32(scale)
    return normalized.astype(np.float32, copy=False).reshape(FEATURE_DIM)


def raw_landmarks_vector(
    points: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Return unnormalized validated landmarks flattened to shape (63,) float32."""
    arr = _validate_points(points)
    return arr.reshape(FEATURE_DIM).copy()


def augment_landmarks(
    points: np.ndarray,
    rng: np.random.Generator,
    num_jitter: int = 2,
    max_angle_deg: float = 15.0,
    jitter_std: float = 0.015,
) -> list[np.ndarray]:
    """Generate original, wrist-mirrored, and z-rotated + jittered (21, 3) variants."""
    if num_jitter < 0:
        raise ValueError(f"num_jitter must be non-negative, got {num_jitter}")

    arr = _validate_points(points)
    origin = arr[0].copy()
    centered = arr - origin
    hand_scale = float(np.max(np.linalg.norm(centered, axis=1)))

    variants: list[np.ndarray] = [arr.copy()]

    mirrored = centered.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    variants.append((mirrored + origin).astype(np.float32, copy=False))

    for _ in range(num_jitter):
        angle_rad = float(np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg)))
        cos_a = float(np.cos(angle_rad))
        sin_a = float(np.sin(angle_rad))
        rot_2d = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

        rotated = centered.copy()
        rotated[:, :2] = rotated[:, :2] @ rot_2d.T
        if hand_scale > 0.0:
            noise = rng.normal(
                0.0, jitter_std * hand_scale, size=rotated.shape
            ).astype(np.float32)
        else:
            noise = np.zeros_like(rotated)
        noise[0] = 0.0
        variants.append((rotated + noise + origin).astype(np.float32, copy=False))

    return variants


def strip_source_id(filename: str) -> str:
    """Extract base source identifier by removing extension and Roboflow suffixes."""
    name = Path(filename.replace("\\", "/")).name
    if _ROBOFLOW_SUFFIX_RE.search(name):
        return _ROBOFLOW_SUFFIX_RE.sub("", name)
    return Path(name).stem


def square_pad_crop(
    image: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    margin: float = 0.20,
) -> np.ndarray:
    """Crop bbox with margin clamped to image bounds and pad with zeros to 1:1 square."""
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

    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(round(bw * margin))
    pad_y = int(round(bh * margin))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(width, x2 + pad_x)
    cy2 = min(height, y2 + pad_y)

    crop = image[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)

    out_shape = (side, side) if image.ndim == 2 else (side, side, image.shape[2])
    canvas = np.zeros(out_shape, dtype=image.dtype)
    top = (side - ch) // 2
    left = (side - cw) // 2
    canvas[top : top + ch, left : left + cw] = crop
    return canvas
