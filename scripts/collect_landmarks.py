"""Công cụ webcam tương tác để thu thập điểm mốc 3D bàn tay VSL lưu trực tiếp ra CSV.

Tổng quan:
    Khi muốn tự quay bộ kiểm thử trên webcam laptop (hoặc thu thêm dữ liệu train)
    mà không cần lưu ảnh/video tốn dung lượng, chạy script này để mở cửa sổ camera
    OpenCV, đưa từng ký hiệu ra trước webcam và bấm phím:
      - `c`: chụp 1 mẫu ngay lập tức
      - `r`: bật chế độ tự chụp mỗi 0.25 giây cho tới khi đủ `samples_per_class`
      - `x`: tắt chế độ tự chụp
      - `n` / `p`: chuyển sang chữ cái kế tiếp / quay lại chữ trước
      - `q`: lưu toàn bộ điểm mốc 3D ra file CSV và thoát
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vsl.dataset import landmarks_to_row, load_landmarks_csv, save_landmarks_csv
from vsl.mediapipe_extractor import HandWorldExtractor

# 23 chữ cái VSL không dấu dùng làm danh sách dự phòng khi chưa có `models/labels.json`.
DEFAULT_VSL_LABELS: tuple[str, ...] = (
    "A", "B", "C", "D", "Đ", "E", "G", "H", "I", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "X", "Y",
)
# Giãn cách 0.25 giây giữa 2 lần tự chụp để các mẫu có biến thiên góc tay tự nhiên.
AUTO_CAPTURE_INTERVAL_S = 0.25


def _dedupe_labels(raw_labels: list[str]) -> list[str]:
    """Viết hoa, xóa khoảng trắng và loại bỏ nhãn trùng lặp nhưng vẫn giữ nguyên thứ tự."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_labels:
        label = str(item).strip().upper()
        if not label or label in seen:
            continue
        seen.add(label)
        cleaned.append(label)
    return cleaned


def resolve_labels(
    labels_arg: str | None = None,
    labels_json: Path | None = None,
) -> list[str]:
    """Xác định danh sách nhãn cần quay theo thứ tự ưu tiên: `--labels` > `--labels-json` > 23 chữ mặc định."""
    if labels_arg is not None:
        parsed = _dedupe_labels(labels_arg.split(","))
        if not parsed:
            raise ValueError("No valid labels provided in --labels.")
        return parsed

    if labels_json is not None:
        json_path = Path(labels_json)
        if json_path.is_file():
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            raw_classes = payload.get("classes") if isinstance(payload, dict) else None
            if not isinstance(raw_classes, list):
                raise ValueError(f"Expected a 'classes' list in {json_path}")
            parsed = _dedupe_labels(raw_classes)
            if not parsed:
                raise ValueError(f"No valid class labels found in {json_path}")
            return parsed

    return list(DEFAULT_VSL_LABELS)


def _display_label(label: str) -> str:
    """Chuyển các chữ tiếng Việt có dấu (như `Đ`) sang ASCII vì font mặc định của OpenCV không vẽ được Unicode."""
    if label == "Đ":
        return "DD (D-stroke)"
    if label.isascii():
        return label
    return label.encode("ascii", errors="replace").decode("ascii")


def _load_existing_rows(output_csv: Path) -> list[dict[str, object]]:
    """Đọc lại các dòng đã quay từ phiên trước khi người dùng chạy kèm cờ `--append`."""
    points, labels, source_ids = load_landmarks_csv(output_csv)
    return [
        landmarks_to_row(str(lbl), str(src), pt)
        for pt, lbl, src in zip(points, labels, source_ids, strict=True)
    ]


def _draw_overlay(
    frame: np.ndarray,
    label: str,
    label_idx: int,
    total_labels: int,
    class_count: int,
    samples_per_class: int,
    total_rows: int,
    hand_detected: bool,
    auto_capture: bool,
    status_msg: str,
) -> None:
    """Vẽ thanh thông tin phía trên (chữ đang quay, số mẫu, trạng thái bắt tay) và hướng dẫn phím phía dưới."""
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (width, 108), (18, 24, 32), -1)

    header = (
        f"[{label_idx + 1}/{total_labels}] Label: {_display_label(label)}"
        f"  |  {class_count}/{samples_per_class} samples  |  Total: {total_rows}"
    )
    cv2.putText(
        frame,
        header,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    hand_text = "HAND: OK" if hand_detected else "HAND: NOT DETECTED"
    hand_color = (80, 220, 120) if hand_detected else (70, 90, 255)
    mode_text = " | AUTO: ON (0.25s)" if auto_capture else ""
    cv2.putText(
        frame,
        f"{hand_text}{mode_text}",
        (14, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        hand_color,
        2,
        cv2.LINE_AA,
    )

    if status_msg:
        cv2.putText(
            frame,
            status_msg,
            (14, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 215, 90),
            1,
            cv2.LINE_AA,
        )

    cv2.rectangle(frame, (0, height - 36), (width, height), (18, 24, 32), -1)
    cv2.putText(
        frame,
        "c: capture 1 | r: auto-capture | x: stop auto | n: next | p: prev | q: save & quit",
        (14, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 225, 235),
        1,
        cv2.LINE_AA,
    )


def collect_landmarks(
    labels: list[str],
    output: Path,
    session_id: str,
    samples_per_class: int,
    model_path: Path,
    camera: int = 0,
    min_confidence: float = 0.5,
    append: bool = False,
) -> int:
    """Mở vòng lặp webcam, trích xuất tọa độ 21x3 cho từng chữ cái và lưu ra file CSV.

    Lưu ý:
        Điểm mốc được trích trên khung hình GỐC chưa lật (khớp với cách MediaPipe
        chạy trên trình duyệt), còn hình hiển thị lên cửa sổ được lật gương
        (`cv2.flip(frame, 1)`) để người dùng dễ căn chỉnh bàn tay hơn.

    Trả về:
        Số dòng mẫu mới thu thập thêm được trong phiên này.
    """
    if not labels:
        raise ValueError("labels must be non-empty.")
    if samples_per_class < 1:
        raise ValueError(f"samples_per_class must be >= 1, got {samples_per_class}")
    cleaned_session = session_id.strip()
    if not cleaned_session:
        raise ValueError("session_id must be non-empty.")

    output_path = Path(output)
    rows: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    if append and output_path.is_file():
        rows = _load_existing_rows(output_path)
        for row in rows:
            lbl = str(row["label"])
            if str(row["source_id"]) == f"{cleaned_session}_{lbl}":
                counts[lbl] += 1
        print(f"Loaded {len(rows)} existing rows from {output_path} (--append).")

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {camera}")

    new_rows_count = 0
    label_idx = 0
    auto_capture = False
    last_capture_time = 0.0
    read_failures = 0
    status_msg = "Ready. Press 'c' to capture or 'r' for auto-capture."

    print(
        f"Collecting {len(labels)} labels ({samples_per_class}/class) "
        f"with session_id={cleaned_session!r} -> {output_path}"
    )
    print(f"Labels: {', '.join(labels)}")

    try:
        with HandWorldExtractor(
            model_path=model_path,
            min_hand_detection_confidence=min_confidence,
        ) as extractor:
            window_name = "VSL Laptop Landmark Collector"
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    read_failures += 1
                    status_msg = "Failed to read frame from webcam."
                    if read_failures >= 30:
                        print(
                            "[warn] Camera stopped returning frames "
                            f"({read_failures} consecutive failures); saving progress."
                        )
                        break
                    time.sleep(0.05)
                    continue
                read_failures = 0

                current_label = labels[label_idx]
                pts = extractor.extract_from_bgr(frame)
                hand_detected = pts is not None
                now = time.monotonic()

                # Ở chế độ tự chụp, cứ 0.25 giây lưu 1 mẫu khi có bàn tay trong khung hình.
                if auto_capture:
                    if counts[current_label] >= samples_per_class:
                        auto_capture = False
                        status_msg = f"Completed {samples_per_class} samples for {_display_label(current_label)}."
                    elif hand_detected and (now - last_capture_time) >= AUTO_CAPTURE_INTERVAL_S:
                        assert pts is not None
                        source_id = f"{cleaned_session}_{current_label}"
                        rows.append(landmarks_to_row(current_label, source_id, pts))
                        counts[current_label] += 1
                        new_rows_count += 1
                        last_capture_time = now
                        status_msg = (
                            f"Auto-captured {_display_label(current_label)} "
                            f"({counts[current_label]}/{samples_per_class})"
                        )
                        if counts[current_label] >= samples_per_class:
                            auto_capture = False
                            status_msg = (
                                f"Completed {samples_per_class} samples for "
                                f"{_display_label(current_label)}. Press 'n' for next."
                            )

                display = cv2.flip(frame, 1)
                _draw_overlay(
                    display,
                    label=current_label,
                    label_idx=label_idx,
                    total_labels=len(labels),
                    class_count=counts[current_label],
                    samples_per_class=samples_per_class,
                    total_rows=len(rows),
                    hand_detected=hand_detected,
                    auto_capture=auto_capture,
                    status_msg=status_msg,
                )
                cv2.imshow(window_name, display)

                # Đọc phím bấm điều khiển (`q`, `c`, `r`, `x`, `n`, `p`).
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    if pts is None:
                        status_msg = "No hand detected - sample skipped."
                    else:
                        source_id = f"{cleaned_session}_{current_label}"
                        rows.append(landmarks_to_row(current_label, source_id, pts))
                        counts[current_label] += 1
                        new_rows_count += 1
                        last_capture_time = now
                        status_msg = (
                            f"Captured {_display_label(current_label)} "
                            f"({counts[current_label]}/{samples_per_class})"
                        )
                elif key == ord("r"):
                    if counts[current_label] >= samples_per_class:
                        auto_capture = False
                        status_msg = f"{_display_label(current_label)} already reached target."
                    else:
                        auto_capture = True
                        status_msg = "Auto-capture ON (every 0.25s). Press 'x' to stop."
                        if hand_detected and (now - last_capture_time) >= AUTO_CAPTURE_INTERVAL_S:
                            assert pts is not None
                            source_id = f"{cleaned_session}_{current_label}"
                            rows.append(landmarks_to_row(current_label, source_id, pts))
                            counts[current_label] += 1
                            new_rows_count += 1
                            last_capture_time = now
                            if counts[current_label] >= samples_per_class:
                                auto_capture = False
                                status_msg = (
                                    f"Completed {samples_per_class} samples for "
                                    f"{_display_label(current_label)}."
                                )
                elif key == ord("x"):
                    auto_capture = False
                    status_msg = "Auto-capture stopped."
                elif key == ord("n"):
                    auto_capture = False
                    if label_idx < len(labels) - 1:
                        label_idx += 1
                        status_msg = f"Switched to {_display_label(labels[label_idx])}"
                    else:
                        status_msg = "Already at the last label."
                elif key == ord("p"):
                    auto_capture = False
                    if label_idx > 0:
                        label_idx -= 1
                        status_msg = f"Switched to {_display_label(labels[label_idx])}"
                    else:
                        status_msg = "Already at the first label."
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if new_rows_count > 0 or not (append and output_path.is_file()):
        save_landmarks_csv(rows, output_path)
        print(f"Saved {len(rows)} total rows ({new_rows_count} new) to {output_path}")
    else:
        print(f"No new rows captured; kept existing {output_path} unchanged.")
    return new_rows_count


def main() -> None:
    """Điểm vào dòng lệnh (`python scripts/collect_landmarks.py`)."""
    parser = argparse.ArgumentParser(
        description="Collect held-out VSL 3D hand_world_landmarks from laptop webcam."
    )
    parser.add_argument(
        "--labels-json",
        type=Path,
        default=Path("models/labels.json"),
        help="Path to labels.json containing class list (falls back to 23 basic VSL letters).",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Optional comma-separated list of labels (overrides --labels-json), e.g. A,B,C.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/test/laptop_test_landmarks.csv"),
        help="Output CSV path for collected world landmarks.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default="laptop_eval_1",
        help="Session identifier prefix attached as source_id = '{session_id}_{label}'.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=15,
        help="Target number of samples to capture per class.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("static/models/hand_landmarker.task"),
        help="Path to MediaPipe hand_landmarker.task model file.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum MediaPipe hand detection confidence.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append new captures to an existing output CSV instead of overwriting it.",
    )
    args = parser.parse_args()

    labels = resolve_labels(labels_arg=args.labels, labels_json=args.labels_json)
    if args.labels is None and not args.labels_json.is_file():
        print(
            f"[info] {args.labels_json} not found; using {len(labels)} default VSL labels."
        )

    collect_landmarks(
        labels=labels,
        output=args.output,
        session_id=args.session_id,
        samples_per_class=args.samples_per_class,
        model_path=args.model_path,
        camera=args.camera,
        min_confidence=args.min_confidence,
        append=args.append,
    )


if __name__ == "__main__":
    main()
