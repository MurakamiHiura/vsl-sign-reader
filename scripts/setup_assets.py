"""Download offline MediaPipe HandLandmarker weights and JS/WASM vendor assets.

Big picture:
    Running this script once fetches:
      1. `static/models/hand_landmarker.task` — Google's pre-trained 21-joint hand
         tracker used by both the browser and the server's `/predict-image` route.
      2. `static/vendor/mediapipe/*` — the JavaScript & WebAssembly engine that
         runs MediaPipe locally inside the browser with zero internet required.

    Because these binary files are large (~15 MB), they are gitignored and
    downloaded automatically during setup (locally or inside `Dockerfile`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

# Official Google Storage URL for the float16 MediaPipe HandLandmarker bundle.
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
# Sanity check: a real .task model is ~7.5 MB; anything < 1 MB is considered corrupt.
MIN_TASK_SIZE_BYTES = 1_000_000

# Pinned @mediapipe/tasks-vision version matching `static/app.js`.
TASKS_VISION_VERSION = "0.10.21"
TASKS_VISION_BASE_URL = (
    f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{TASKS_VISION_VERSION}"
)
VENDOR_FILES = (
    "vision_bundle.mjs",
    "wasm/vision_wasm_internal.js",
    "wasm/vision_wasm_internal.wasm",
    "wasm/vision_wasm_nosimd_internal.js",
    "wasm/vision_wasm_nosimd_internal.wasm",
)


def download_file(url: str, dest: Path) -> Path:
    """Stream-download `url` to `dest` atomically using a `.part` temporary file.

    Why we write to `.part` first and rename at the end:
        If the download is interrupted halfway (e.g. Wi-Fi drops or Ctrl+C),
        the partial file is deleted cleanly instead of leaving a corrupted file
        that would confuse future runs.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(f"{dest.suffix}.part")

    try:
        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
        tmp_path.replace(dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return dest


def setup_assets(project_root: Path | None = None, force: bool = False) -> list[Path]:
    """Ensure the MediaPipe `.task` model and all browser JS/WASM files exist locally.

    Skips files that are already present unless `force=True` is passed.

    Args:
        project_root: Root directory of the repo (defaults to parent of `scripts/`).
        force: If True, re-download every file even if it already exists.

    Returns:
        List of all verified/downloaded file paths.
    """
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    downloaded_or_verified: list[Path] = []

    task_dest = root / "static" / "models" / "hand_landmarker.task"
    if not force and task_dest.exists() and task_dest.stat().st_size > MIN_TASK_SIZE_BYTES:
        print(f"[skip] {task_dest.relative_to(root)} ({task_dest.stat().st_size:,} bytes)")
    else:
        print(f"[download] {HAND_LANDMARKER_URL} -> {task_dest.relative_to(root)}")
        download_file(HAND_LANDMARKER_URL, task_dest)
        print(f"[ok] {task_dest.relative_to(root)} ({task_dest.stat().st_size:,} bytes)")
    downloaded_or_verified.append(task_dest)

    vendor_root = root / "static" / "vendor" / "mediapipe"
    for rel_path in VENDOR_FILES:
        dest = vendor_root / rel_path
        url = f"{TASKS_VISION_BASE_URL}/{rel_path}"
        if not force and dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {dest.relative_to(root)} ({dest.stat().st_size:,} bytes)")
        else:
            print(f"[download] {url} -> {dest.relative_to(root)}")
            download_file(url, dest)
            print(f"[ok] {dest.relative_to(root)} ({dest.stat().st_size:,} bytes)")
        downloaded_or_verified.append(dest)

    return downloaded_or_verified


def main() -> None:
    """Command-line entry point (`python scripts/setup_assets.py [--force]`)."""
    parser = argparse.ArgumentParser(
        description="Download offline MediaPipe task model and JS/WASM assets."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download assets even if they already exist locally.",
    )
    args = parser.parse_args()
    setup_assets(force=args.force)


if __name__ == "__main__":
    main()
