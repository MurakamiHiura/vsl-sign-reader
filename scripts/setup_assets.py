"""Tải sẵn bộ trọng số MediaPipe HandLandmarker và thư viện JS/WASM để chạy ngoại tuyến.

Tổng quan:
    Chạy script này 1 lần sẽ tải về:
      1. `static/models/hand_landmarker.task` — mô hình theo dõi 21 khớp tay của Google,
         dùng chung cho cả trình duyệt và API `/predict-image` phía server.
      2. `static/vendor/mediapipe/*` — bộ lõi JavaScript & WebAssembly giúp trình duyệt
         tự chạy MediaPipe cục bộ ngay cả khi không có Wi-Fi.

    Vì các file nhị phân này khá nặng (~15 MB), chúng được đưa vào `.gitignore` và
    tự động tải khi cài đặt (chạy tay trên máy hoặc tự chạy lúc build `Dockerfile`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

# Đường dẫn chính thức của Google cho mô hình MediaPipe HandLandmarker bản float16.
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
# Kiểm tra sơ bộ: file .task chuẩn nặng ~7.5 MB; nhỏ hơn 1 MB nghĩa là file bị lỗi/tải dở.
MIN_TASK_SIZE_BYTES = 1_000_000

# Phiên bản @mediapipe/tasks-vision ghim cố định cho khớp với `static/app.js`.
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
    """Tải file từ `url` xuống `dest` theo luồng qua file tạm `.part` để chống hỏng file.

    Tại sao ghi ra `.part` trước rồi mới đổi tên:
        Nếu đang tải mà rớt mạng hoặc bấm Ctrl+C, file `.part` dở dang sẽ bị xóa sạch
        thay vì để lại file hỏng khiến các lần chạy sau hiểu nhầm là đã tải xong.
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
    """Đảm bảo file `.task` và toàn bộ file JS/WASM của MediaPipe đã có sẵn trên máy.

    Tự động bỏ qua những file đã tồn tại trừ khi truyền cờ `force=True`.

    Tham số:
        project_root: Thư mục gốc của đồ án (mặc định lấy thư mục cha của `scripts/`).
        force: Nếu True, tải đè lại toàn bộ file dù đã có.

    Trả về:
        Danh sách đường dẫn tất cả các file đã kiểm tra/tải xong.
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
    """Điểm vào dòng lệnh (`python scripts/setup_assets.py [--force]`)."""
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
