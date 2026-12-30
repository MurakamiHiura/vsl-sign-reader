"""Extract 3D MediaPipe hand_world_landmarks from a raw VSL image dataset to CSV.

Big picture:
    Our classifier does NOT train directly on raw RGB pixels (which are huge
    and sensitive to lighting/backgrounds). Instead, this script runs MediaPipe
    HandLandmarker over every image in a raw dataset to turn each photo into
    a compact row of 63 numbers (21 3D hand joints: x0..z20), and writes the
    result to a lightweight CSV file (`data/processed/*.csv`) for fast training.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.dataset import (
    discover_samples,
    landmarks_to_row,
    read_image_bgr,
    save_landmarks_csv,
    yolo_norm_to_xyxy,
)
from vsl.landmarks import square_pad_crop
from vsl.mediapipe_extractor import HandWorldExtractor


def extract_dataset_landmarks(
    raw_dir: Path,
    out_csv: Path,
    model_path: Path,
    margin: float = 0.20,
    min_confidence: float = 0.5,
    allowed_labels: set[str] | None = None,
    dedupe_source_id: bool = False,
) -> tuple[int, int]:
    """Run MediaPipe on every discovered image and save detected 3D landmarks to CSV.

    Step-by-step:
        1. Discover all labeled images in `raw_dir` (YOLO or class-folder).
        2. For YOLO datasets, crop around the hand box with 20% margin & square pad.
        3. Run `HandWorldExtractor.extract_from_bgr()` to get `(21, 3)` coordinates.
        4. If `--dedupe-source-id` is enabled (useful for Roboflow exports that
           contain multiple augmented copies per photo), keep at most one detected
           sample per `(label, source_id)` so one photo doesn't get over-counted.
        5. Save all valid rows to `out_csv` and print a detection-rate summary table.

    Returns:
        `(detected_all, total_all)` counts of hands successfully extracted vs. scanned.
    """
    samples = discover_samples(raw_dir, allowed_labels=allowed_labels)
    if not samples:
        raise ValueError(f"No labeled samples found in {raw_dir}")

    total_by_label: Counter[str] = Counter()
    detected_by_label: Counter[str] = Counter()
    seen_sources: set[tuple[str, str]] = set()
    rows: list[dict[str, object]] = []

    with HandWorldExtractor(
        model_path=model_path,
        min_hand_detection_confidence=min_confidence,
    ) as extractor:
        for sample in samples:
            source_key = (sample.label, sample.source_id)
            if dedupe_source_id and source_key in seen_sources:
                continue

            total_by_label[sample.label] += 1
            bgr = read_image_bgr(sample.image_path)
            if bgr is None:
                continue

            roi = bgr
            if sample.bbox_norm is not None:
                h, w = bgr.shape[:2]
                try:
                    xyxy = yolo_norm_to_xyxy(sample.bbox_norm, w, h)
                    roi = square_pad_crop(bgr, xyxy, margin=margin)
                except ValueError:
                    continue

            points = extractor.extract_from_bgr(roi)
            if points is None:
                continue

            if dedupe_source_id:
                seen_sources.add(source_key)
            detected_by_label[sample.label] += 1
            rows.append(landmarks_to_row(sample.label, sample.source_id, points))

    save_landmarks_csv(rows, out_csv)

    print("Hand detection rate by class:")
    print(f"{'Label':<10} {'Detected':>9} {'Total':>8} {'Rate':>8}")
    print("-" * 39)
    for label in sorted(total_by_label.keys()):
        total = total_by_label[label]
        detected = detected_by_label[label]
        rate = (detected / total) * 100.0 if total else 0.0
        print(f"{label:<10} {detected:>9} {total:>8} {rate:>7.1f}%")

    total_all = sum(total_by_label.values())
    detected_all = len(rows)
    overall_rate = (detected_all / total_all) * 100.0 if total_all else 0.0
    print("-" * 39)
    print(f"{'TOTAL':<10} {detected_all:>9} {total_all:>8} {overall_rate:>7.1f}%")
    print(f"Saved {detected_all} landmark rows to {out_csv}")
    return detected_all, total_all


def main() -> None:
    """Command-line entry point (`python scripts/extract_landmarks.py --raw-dir ...`)."""
    parser = argparse.ArgumentParser(
        description="Extract 21x3 MediaPipe hand_world_landmarks from raw VSL dataset."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to raw VSL dataset (YOLO or class-folder layout).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("data/processed/train_landmarks.csv"),
        help="Output CSV path for extracted world landmarks.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("static/models/hand_landmarker.task"),
        help="Path to MediaPipe hand_landmarker.task model file.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.20,
        help="Crop margin ratio applied around YOLO bounding boxes.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum MediaPipe hand detection confidence.",
    )
    parser.add_argument(
        "--allowed-labels",
        nargs="*",
        default=None,
        help="Optional subset of class labels to include.",
    )
    parser.add_argument(
        "--dedupe-source-id",
        action="store_true",
        help="Keep at most one successfully detected sample per (label, source_id).",
    )
    args = parser.parse_args()
    allowed = set(args.allowed_labels) if args.allowed_labels else None
    extract_dataset_landmarks(
        raw_dir=args.raw_dir,
        out_csv=args.out_csv,
        model_path=args.model_path,
        margin=args.margin,
        min_confidence=args.min_confidence,
        allowed_labels=allowed,
        dedupe_source_id=args.dedupe_source_id,
    )


if __name__ == "__main__":
    main()
