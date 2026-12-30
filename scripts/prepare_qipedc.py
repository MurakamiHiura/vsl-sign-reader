"""Prepare static VSL alphabet + digit frame dataset from the Kaggle QIPEDC video archive.

Big picture:
    The Kaggle QIPEDC dataset contains studio `.mp4` videos of Vietnamese Sign
    Language across 3 regional dialects (B = Bắc/North, N = Nam/South, T = Trung/Central),
    including 23 base letters, 6 accented vowels (Ă, Â, Ê, Ô, Ơ, Ư), and 10 digits (0–9).

    Because our classifier recognizes static hand shapes (fingerspelling), this
    script reads `Dataset/Labels/label.csv`, filters for those 39 static signs,
    and extracts 20 evenly spaced frames from the steady middle 30%–70% of each
    video (ignoring the beginning/end where the signer is raising or lowering
    their hand), saving them into clean class folders `data/raw/qipedc_vsl/<LABEL>/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import pandas as pd

# Make `src/vsl` importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# The 39 static VSL classes supported by this project: 23 + 6 + 10 = 39.
BASE_23_LETTERS = [
    "a", "b", "c", "d", "đ", "e", "g", "h", "i", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "x", "y",
]
ACCENTED_6_VOWELS = ["ă", "â", "ê", "ô", "ơ", "ư"]
DIGITS_10 = [str(d) for d in range(10)]

# Matches regional suffixes at the end of QIPEDC filenames (e.g. `D0001B.mp4`).
REGION_SUFFIX_RE = re.compile(r"([BNT])\.mp4$", re.IGNORECASE)


def canonicalize_qipedc_label(raw_label: str) -> str | None:
    """Map raw QIPEDC `label.csv` text to a clean uppercase VSL class, or `None` to skip.

    Example:
        `"0 (số không)"` -> `"0"`
        `"đ"`            -> `"Đ"`
        `"xin chào"`     -> `None` (dynamic word, not a static letter/digit)
    """
    text = str(raw_label).strip().lower()
    if text == "0 (số không)":
        return "0"
    if text in DIGITS_10:
        return text
    if text in BASE_23_LETTERS or text in ACCENTED_6_VOWELS:
        return text.upper()
    return None


def extract_region(video_name: str) -> str:
    """Read the regional dialect tag (`'B'`, `'N'`, `'T'`, or `'ALL'`) from a video filename."""
    match = REGION_SUFFIX_RE.search(video_name.strip())
    return match.group(1).upper() if match else "ALL"


def save_image_bgr(path: Path, image: np.ndarray) -> None:
    """Save an OpenCV BGR image safely even when folder names contain Vietnamese accents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def prepare_qipedc_frames(
    archive_dir: Path,
    out_dir: Path,
    include_digits: bool = True,
    include_accented: bool = True,
    region: str = "all",
    frames_per_video: int = 20,
    start_ratio: float = 0.30,
    end_ratio: float = 0.70,
) -> dict[str, int]:
    """Extract steady middle-window video frames into `out_dir/<LABEL>/*.jpg`.

    Args:
        archive_dir: Folder containing extracted Kaggle QIPEDC (`Dataset/Labels`, `Dataset/Videos`).
        out_dir: Output folder-per-class image directory.
        include_digits: Whether to include digits `0–9`.
        include_accented: Whether to include `Ă, Â, Ê, Ô, Ơ, Ư`.
        region: Dialect filter (`"all"`, `"B"`, `"N"`, or `"T"`).
        frames_per_video: Number of frames sampled per video (default: 20).
        start_ratio: Start of steady hold window as fraction of video length (0.30 = 30%).
        end_ratio: End of steady hold window as fraction of video length (0.70 = 70%).

    Returns:
        Dictionary mapping each class label -> total frames saved.
    """
    label_csv = archive_dir / "Dataset" / "Labels" / "label.csv"
    videos_dir = archive_dir / "Dataset" / "Videos"
    if not label_csv.exists():
        raise FileNotFoundError(f"QIPEDC label.csv not found: {label_csv}")
    if not videos_dir.exists():
        raise FileNotFoundError(f"QIPEDC Videos directory not found: {videos_dir}")

    allowed = {c.upper() for c in BASE_23_LETTERS}
    if include_accented:
        allowed |= {c.upper() for c in ACCENTED_6_VOWELS}
    if include_digits:
        allowed |= set(DIGITS_10)

    df = pd.read_csv(label_csv)
    df["canonical"] = df["LABEL"].map(canonicalize_qipedc_label)
    df = df[df["canonical"].isin(allowed)].copy()
    df["region"] = df["VIDEO"].astype(str).map(extract_region)

    # Optionally keep only one regional dialect (falling back to any available video if absent).
    region_norm = region.strip().upper()
    if region_norm != "ALL":
        selected_rows = []
        for label, group in df.groupby("canonical", sort=True):
            preferred = group[group["region"].isin([region_norm, "ALL"])]
            if preferred.empty:
                preferred = group.iloc[[0]]
            selected_rows.append(preferred)
        df = pd.concat(selected_rows, ignore_index=True)

    counts: dict[str, int] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    # Open each video and sample evenly spaced frame indices between start_ratio and end_ratio.
    for _, row in df.sort_values(["canonical", "VIDEO"]).iterrows():
        label = str(row["canonical"])
        video_name = str(row["VIDEO"]).strip()
        video_path = videos_dir / video_name
        if not video_path.exists():
            print(f"[WARN] Missing video: {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            print(f"[WARN] Unreadable video: {video_path}")
            continue

        start_idx = max(0, int(total_frames * start_ratio))
        end_idx = min(total_frames - 1, max(start_idx, int(total_frames * end_ratio)))
        indices = np.unique(
            np.linspace(start_idx, end_idx, num=max(1, frames_per_video), dtype=int)
        )

        stem = Path(video_name).stem
        saved = 0
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            out_path = out_dir / label / f"{stem}_f{int(idx):03d}.jpg"
            save_image_bgr(out_path, frame)
            saved += 1
        cap.release()
        counts[label] = counts.get(label, 0) + saved

    print(
        f"Prepared {sum(counts.values())} frames across {len(counts)} classes "
        f"(region={region_norm}, videos={len(df)}) -> {out_dir}"
    )
    return counts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Define and parse CLI flags for `scripts/prepare_qipedc.py`."""
    parser = argparse.ArgumentParser(
        description="Extract static VSL alphabet & digit frames from Kaggle QIPEDC archive."
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("data/raw/archive"),
        help="Path to extracted Kaggle archive containing Dataset/Labels and Dataset/Videos",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/qipedc_vsl"),
        help="Output folder-per-class image directory",
    )
    parser.add_argument(
        "--no-digits",
        action="store_true",
        help="Exclude digits 0-9",
    )
    parser.add_argument(
        "--no-accented",
        action="store_true",
        help="Exclude Vietnamese accented vowels (Ă, Â, Ê, Ô, Ơ, Ư)",
    )
    parser.add_argument(
        "--region",
        default="all",
        choices=["all", "B", "N", "T", "b", "n", "t"],
        help="Regional variant filter: all (default), B (North), N (South), T (Central)",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=20,
        help="Number of middle-window frames to extract per video (default: 20)",
    )
    parser.add_argument("--start-ratio", type=float, default=0.30)
    parser.add_argument("--end-ratio", type=float, default=0.70)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point returning exit code 0 on success."""
    args = parse_args(argv)
    prepare_qipedc_frames(
        archive_dir=args.archive_dir,
        out_dir=args.out_dir,
        include_digits=not args.no_digits,
        include_accented=not args.no_accented,
        region=args.region,
        frames_per_video=args.frames_per_video,
        start_ratio=args.start_ratio,
        end_ratio=args.end_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
