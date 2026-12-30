"""Audit raw VSL dataset class counts and generate a visual pose reference grid.

Big picture:
    Before training an AI model, you should ALWAYS inspect your data!
    This script scans a raw dataset (YOLO or class-folder), prints a table of
    how many images exist for each sign, flags underrepresented classes (<20
    images), and generates `reports/pose_reference.png` showing 1 example photo
    per sign so you can visually verify every class label matches the right pose.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib

# Use non-interactive "Agg" backend so saving PNGs works on headless servers/CI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.dataset import LabeledSample, discover_samples, read_image_bgr, yolo_norm_to_xyxy
from vsl.landmarks import square_pad_crop


def _load_sample_rgb(sample: LabeledSample, margin: float = 0.20) -> object | None:
    """Load one sample as an RGB image, cropping to its YOLO hand box if present."""
    bgr = read_image_bgr(sample.image_path)
    if bgr is None:
        return None
    if sample.bbox_norm is not None:
        h, w = bgr.shape[:2]
        try:
            xyxy = yolo_norm_to_xyxy(sample.bbox_norm, w, h)
            bgr = square_pad_crop(bgr, xyxy, margin=margin)
        except ValueError:
            return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def audit_dataset(
    raw_dir: Path,
    out_grid: Path,
    min_samples_warn: int = 20,
    allowed_labels: set[str] | None = None,
) -> dict[str, int]:
    """Print per-class counts, warn on tiny classes, and save `pose_reference.png`.

    Args:
        raw_dir: Path to raw VSL dataset directory.
        out_grid: Destination PNG path for the visual pose reference sheet.
        min_samples_warn: Print a warning for classes with fewer images than this.
        allowed_labels: Optional subset of labels to audit.

    Returns:
        Dictionary mapping each label -> number of discovered images.
    """
    samples = discover_samples(raw_dir, allowed_labels=allowed_labels)
    if not samples:
        raise ValueError(f"No labeled samples found in {raw_dir}")

    counts: Counter[str] = Counter()
    by_label: dict[str, list[LabeledSample]] = defaultdict(list)
    for sample in samples:
        counts[sample.label] += 1
        by_label[sample.label].append(sample)

    sorted_labels = sorted(counts.keys())
    print(f"Dataset audit: {len(samples)} total samples across {len(sorted_labels)} classes")
    print(f"{'Label':<10} {'Count':>8}  Status")
    print("-" * 32)
    low_count_labels: list[str] = []
    for label in sorted_labels:
        count = counts[label]
        status = "OK" if count >= min_samples_warn else f"WARN (<{min_samples_warn})"
        if count < min_samples_warn:
            low_count_labels.append(label)
        print(f"{label:<10} {count:>8}  {status}")

    if low_count_labels:
        print(
            f"\n[WARN] Underrepresented classes (<{min_samples_warn} images): "
            + ", ".join(low_count_labels)
        )

    # Render a grid (up to 6 columns wide) with 1 readable sample image per class.
    cols = min(6, max(1, len(sorted_labels)))
    rows = math.ceil(len(sorted_labels) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for idx, label in enumerate(sorted_labels):
        ax = axes_flat[idx]
        rgb = None
        for candidate in by_label[label]:
            rgb = _load_sample_rgb(candidate)
            if rgb is not None:
                break
        if rgb is not None:
            ax.imshow(rgb)
        else:
            ax.text(0.5, 0.5, "Unreadable", ha="center", va="center")
        ax.set_title(f"{label} (n={counts[label]})", fontsize=10)
        ax.axis("off")

    # Hide unused trailing cells in the bottom row.
    for ax in axes_flat[len(sorted_labels) :]:
        ax.axis("off")

    fig.suptitle("VSL Dataset Pose Reference (1 Sample / Class)", fontsize=13)
    fig.tight_layout()
    out_grid.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_grid, dpi=150)
    plt.close(fig)
    print(f"\nSaved pose reference grid to {out_grid}")
    return dict(counts)


def main() -> None:
    """Command-line entry point (`python scripts/audit_dataset.py --raw-dir ...`)."""
    parser = argparse.ArgumentParser(
        description="Audit VSL dataset class counts and generate pose_reference.png."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to raw VSL dataset (YOLO or class-folder layout).",
    )
    parser.add_argument(
        "--out-grid",
        type=Path,
        default=Path("reports/pose_reference.png"),
        help="Output path for the reference pose grid image.",
    )
    parser.add_argument(
        "--min-samples-warn",
        type=int,
        default=20,
        help="Warn when a class has fewer than this many images.",
    )
    parser.add_argument(
        "--allowed-labels",
        nargs="*",
        default=None,
        help="Optional subset of class labels to include.",
    )
    args = parser.parse_args()
    allowed = set(args.allowed_labels) if args.allowed_labels else None
    audit_dataset(
        raw_dir=args.raw_dir,
        out_grid=args.out_grid,
        min_samples_warn=args.min_samples_warn,
        allowed_labels=allowed,
    )


if __name__ == "__main__":
    main()
