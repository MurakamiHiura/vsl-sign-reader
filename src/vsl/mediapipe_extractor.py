"""MediaPipe HandLandmarker wrapper for extracting 3D metric world landmarks.

Big picture:
    MediaPipe is Google's pre-trained hand-tracking library. Given any photo of
    a hand, it finds 21 3D hand joints (wrist + 4 joints per finger) in real-world
    meters (`hand_world_landmarks`). This module wraps MediaPipe in a clean Python
    class used by:
      - `scripts/extract_landmarks.py` (offline dataset preparation)
      - `scripts/collect_landmarks.py` (laptop webcam test-set collection)
      - `app/main.py` (`POST /predict-image` fallback when uploading a photo)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from vsl.landmarks import NUM_LANDMARKS

# Re-export the `vision` module so unit tests can mock `HandLandmarker` cleanly.
from mediapipe.tasks.python import vision  # noqa: F401


class HandWorldExtractor:
    """Context-managed wrapper around MediaPipe HandLandmarker.

    Usage:
        with HandWorldExtractor(Path("static/models/hand_landmarker.task")) as ext:
            points = ext.extract_from_bgr(bgr_image)  # returns (21, 3) array or None

    Using `with ... as ...` guarantees the underlying C++ MediaPipe resources
    are freed automatically when done.
    """

    def __init__(
        self,
        model_path: Path,
        min_hand_detection_confidence: float = 0.5,
        num_hands: int = 1,
    ) -> None:
        """Load the `.task` MediaPipe model file into memory.

        Args:
            model_path: Path to `hand_landmarker.task` downloaded by `setup_assets.py`.
            min_hand_detection_confidence: Minimum score (0..1) required to accept a hand.
            num_hands: Maximum number of hands to detect per image (VSL letters use 1).
        """
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"HandLandmarker model not found: {path}")

        # Pass the raw bytes buffer instead of a file path string so Windows
        # folders with non-ASCII/Vietnamese characters never fail inside C++.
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
        """Enter `with` block and return this extractor instance."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Exit `with` block and release MediaPipe resources."""
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe HandLandmarker C++ resources safely."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def extract_from_bgr(self, bgr_image: np.ndarray) -> np.ndarray | None:
        """Detect one hand in an OpenCV BGR image and return its 21x3 3D coordinates.

        Steps:
            1. Validate the input image has shape (height, width, 3).
            2. Convert color order from OpenCV's BGR to MediaPipe's RGB.
            3. Run MediaPipe HandLandmarker detection.
            4. Extract the first detected hand's `hand_world_landmarks` (3D meters).

        Args:
            bgr_image: OpenCV color image as a uint8 NumPy array of shape (H, W, 3).

        Returns:
            Float32 NumPy array of shape `(21, 3)` if a valid hand is found,
            or `None` if no hand is detected.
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

        # OpenCV stores pixels as Blue-Green-Red; MediaPipe expects Red-Green-Blue.
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_world_landmarks:
            return None

        # Take the primary detected hand and verify all 21 joints are finite numbers.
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
