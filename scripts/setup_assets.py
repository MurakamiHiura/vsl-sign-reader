"""Download offline MediaPipe HandLandmarker weights and JS/WASM vendor assets."""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MIN_TASK_SIZE_BYTES = 1_000_000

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
    """Download ``url`` to ``dest`` following redirects via a temporary file."""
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
    """Ensure local MediaPipe `.task` model and `@mediapipe/tasks-vision` assets exist."""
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
