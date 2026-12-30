"""Canonical 3D world-landmark normalization, augmentation, and source ID helpers.

Big picture:
    MediaPipe detects a hand as 21 3D points (joints such as wrist, knuckles,
    and fingertips), where each point has (x, y, z) coordinates in meters.
    This file prepares those 21x3 points so our machine-learning classifier can
    recognize the hand shape reliably regardless of hand size, hand position,
    left vs. right hand, or slight wrist tilt.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

# MediaPipe always outputs 21 hand joints, each with 3 coordinates (x, y, z).
# Flattening 21 * 3 gives a 63-number feature vector fed into the classifier.
NUM_LANDMARKS = 21
FEATURE_DIM = 63

# Guard threshold to reject broken hands where all 21 points collapsed to 0.
_MIN_SCALE = 1e-6

# Roboflow exports augmented images with names like "A_12_jpg.rf.abc123.jpg".
# This regex strips the ".rf.<hash>" suffix so all augmented copies of the same
# original photo share one source_id and never leak across train/validation splits.
_ROBOFLOW_SUFFIX_RE = re.compile(
    r"(?:_(?:jpg|jpeg|png))?\.rf\.[A-Za-z0-9]+(?:\.[^.]+)?$",
    re.IGNORECASE,
)


def _validate_points(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Validate and convert raw landmark input into a clean (21, 3) float32 array.

    What it checks:
        1. The input can be converted to numbers (float32).
        2. Its shape is strictly (21, 3) — 21 joints, 3 coordinates each.
        3. None of the numbers are NaN (Not-a-Number) or Infinity.

    Raises:
        ValueError: If any of the checks above fail.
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
    """Make a 21x3 hand pose invariant to position and hand size, returning 63 numbers.

    Why this is needed:
        A big hand close to the camera and a small hand far away look different
        in raw coordinates even when signing the exact same letter.

    How it works:
        1. Shift all 21 points so point 0 (the wrist) sits at the origin (0, 0, 0).
           This removes hand position from the features.
        2. Measure the largest 3D distance (L2 norm) from the wrist to any joint.
        3. Divide every coordinate by that largest distance so the hand fits inside
           a unit sphere of radius 1. This removes hand size differences.
        4. Flatten the (21, 3) grid into a 1D vector of length 63 for scikit-learn.

    Args:
        points: 21x3 hand world landmarks in meters.

    Returns:
        1D float32 numpy array of shape (63,).
    """
    arr = _validate_points(points)
    # Step 1: Subtract the wrist (arr[0]) from every joint.
    centered = arr - arr[0]
    # Step 2: Compute Euclidean distance of each joint from the wrist, then take max.
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if not np.isfinite(scale) or scale < _MIN_SCALE:
        raise ValueError(f"Degenerate landmark scale: {scale}")
    # Step 3 & 4: Scale to unit size and flatten from (21, 3) to (63,).
    normalized = centered / np.float32(scale)
    return normalized.astype(np.float32, copy=False).reshape(FEATURE_DIM)


def raw_landmarks_vector(
    points: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """Flatten raw (21, 3) landmarks into 63 numbers WITHOUT normalization.

    Why this exists:
        Used as the baseline in our ablation study ("raw" vs "normalized" vs
        "normalized_augmented") to prove mathematically that wrist+scale
        normalization improves accuracy.

    Args:
        points: 21x3 hand world landmarks.

    Returns:
        1D float32 numpy array of shape (63,).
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
    """Create realistic synthetic variations of one training hand pose.

    Why this is needed:
        Real users sign with either their left or right hand, tilt their wrist
        slightly, and have small webcam tracking noise. Generating these variants
        during training (ONLY on the training fold, never on validation/test)
        makes the model generalize much better to live webcam use.

    Variants returned for 1 input hand (4 total by default):
        1. Original hand pose.
        2. Horizontal mirror (flips x -> -x around the wrist) to teach left/right
           hand symmetry.
        3..N. Random in-plane wrist rotations within [-max_angle_deg, +max_angle_deg]
           plus tiny Gaussian noise scaled proportionally to hand size (keeping
           the wrist anchor fixed at 0 noise).

    Args:
        points: Input (21, 3) hand world landmarks.
        rng: Seeded NumPy random generator for reproducible results.
        num_jitter: Number of rotated+jittered copies to generate (default: 2).
        max_angle_deg: Max wrist rotation angle in degrees (default: 15.0).
        jitter_std: Noise strength as a fraction of hand size (default: 1.5%).

    Returns:
        List of (21, 3) float32 numpy arrays (length = 2 + num_jitter).
    """
    if num_jitter < 0:
        raise ValueError(f"num_jitter must be non-negative, got {num_jitter}")

    arr = _validate_points(points)
    origin = arr[0].copy()
    centered = arr - origin
    hand_scale = float(np.max(np.linalg.norm(centered, axis=1)))

    # Variant 1: Original unmodified pose.
    variants: list[np.ndarray] = [arr.copy()]

    # Variant 2: Mirror horizontally (simulates the opposite hand).
    mirrored = centered.copy()
    mirrored[:, 0] = -mirrored[:, 0]
    variants.append((mirrored + origin).astype(np.float32, copy=False))

    # Variants 3+: Slight 2D wrist rotation around the z-axis + tiny sensor noise.
    for _ in range(num_jitter):
        angle_rad = float(np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg)))
        cos_a = float(np.cos(angle_rad))
        sin_a = float(np.sin(angle_rad))
        rot_2d = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)

        rotated = centered.copy()
        # Rotate (x, y) coordinates using the 2x2 rotation matrix.
        rotated[:, :2] = rotated[:, :2] @ rot_2d.T
        if hand_scale > 0.0:
            # Scale noise relative to hand_scale so it works identically in meters or unit scale.
            noise = rng.normal(
                0.0, jitter_std * hand_scale, size=rotated.shape
            ).astype(np.float32)
        else:
            noise = np.zeros_like(rotated)
        # Keep the wrist joint anchored with zero noise.
        noise[0] = 0.0
        variants.append((rotated + noise + origin).astype(np.float32, copy=False))

    return variants


def strip_source_id(filename: str) -> str:
    """Extract the base original photo ID from a filename to prevent data leakage.

    Example:
        "hand_01_jpg.rf.9a8b7c6d.jpg" -> "hand_01"
        "A_001.jpg"                   -> "A_001"

    Why this matters:
        Roboflow creates multiple augmented images from the same original photo.
        By giving all of them the same source_id, StratifiedGroupKFold keeps
        them together in the same fold so the test fold never cheats by seeing
        a near-duplicate of a training photo.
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
    """Crop a hand bounding box with breathing room and pad it into a 1:1 square.

    Why this is needed:
        YOLO datasets provide tight rectangular boxes around the hand.
        MediaPipe detects hands much more reliably when there is a 20% margin
        around the fingers and the crop is padded to a square without stretching
        (distorting) the hand's proportions.

    Args:
        image: Input OpenCV image as a 2D (grayscale) or 3D (color) numpy array.
        bbox_xyxy: Bounding box coordinates (x1, y1, x2, y2) in pixels.
        margin: Extra border ratio added around the box (0.20 = 20% on each side).

    Returns:
        Square cropped image with black (zero) padding on the shorter sides.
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

    # Expand the box by `margin` on all four sides, clamped inside the image edges.
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(round(bw * margin))
    pad_y = int(round(bh * margin))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(width, x2 + pad_x)
    cy2 = min(height, y2 + pad_y)

    # Cut out the hand region and paste it centered onto a black square canvas.
    crop = image[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)

    out_shape = (side, side) if image.ndim == 2 else (side, side, image.shape[2])
    canvas = np.zeros(out_shape, dtype=image.dtype)
    top = (side - ch) // 2
    left = (side - cw) // 2
    canvas[top : top + ch, left : left + cw] = crop
    return canvas
