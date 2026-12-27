"""MediaPipe HandLandmarker wrapper for extracting 3D metric world landmarks."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from vsl.landmarks import NUM_LANDMARKS

# Re-export vision module for clean testing/monkeypatching.
from mediapipe.tasks.python import vision  # noqa: F401


class HandWorldExtractor:
    """Context-managed extractor returning (21, 3) float32 hand_world_landmarks."""

    def __init__(
        self,
        model_path: Path,
        min_hand_detection_confidence: float = 0.5,
        num_hands: int = 1,
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"HandLandmarker model not found: {path}")

        # Load via buffer so Windows paths with non-ASCII characters never fail in C++.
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
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe HandLandmarker resources safely."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def extract_from_bgr(self, bgr_image: np.ndarray) -> np.ndarray | None:
        """Detect a single hand in a BGR image and return (21, 3) world landmarks."""
        if self._landmarker is None:
            raise RuntimeError("HandWorldExtractor is closed")
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
            or bgr_image.size == 0
        ):
            raise ValueError("Expected non-empty BGR image with shape (H, W, 3)")

        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_world_landmarks:
            return None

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
