# VSL Live Fingerspelling Reader — Kế Hoạch Triển Khai (Implementation Plan)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng hoàn chỉnh hệ thống đọc chữ cái Ngôn ngữ Ký hiệu Việt Nam (VSL) theo thời gian thực qua camera trước laptop, có FastAPI tách riêng, giao diện HTML/JS chạy được offline cục bộ, tầng LLM khôi phục dấu tiếng Việt, bộ kiểm thử `pytest`, báo cáo đánh giá không rò rỉ dữ liệu và đóng gói Docker deploy miễn phí lên Hugging Face Spaces trước hạn Thứ Tư 30/12/2026.

**Architecture:** MediaPipe Hand Landmarker trích xuất 21 điểm mốc 3D hệ mét (`hand_world_landmarks`) được chuẩn hóa bất biến vị trí/tỷ lệ và phân loại bằng mô hình `scikit-learn` tốt nhất (so sánh KNN, RandomForest, SVM, MLP qua `GroupKFold`). FastAPI phục vụ `/health`, `/predict`, `/predict-image`, `/format-text` (Gemini/Groq kèm fallback) và mount giao diện HTML/JS tối giản chạy MediaPipe ngay trên trình duyệt để gửi JSON nhẹ (<1 KB) lên API.

**Tech Stack:** Python 3.14, `mediapipe==1.5.0`, `scikit-learn==1.10.0`, `numpy`, `pandas`, `matplotlib`, `joblib`, `opencv-python`, `fastapi`, `uvicorn`, `httpx`, `pydantic`, `python-multipart`, `pytest`, Vanilla HTML5/CSS/ES Modules + `@mediapipe/tasks-vision`, Docker (Hugging Face Spaces, port `7860`).

**Spec:** [2026-12-27-vsl-sign-reader-design.md](file:///c:/Users/Hiura/Downloads/AIPython/vsl-sign-reader/docs/superpowers/specs/2026-12-27-vsl-sign-reader-design.md) (bản tiếng Việt: [2026-12-27-vsl-sign-reader-design.vi.md](file:///c:/Users/Hiura/Downloads/AIPython/vsl-sign-reader/docs/superpowers/specs/2026-12-27-vsl-sign-reader-design.vi.md))

---

## Global Constraints

- Thư mục dự án: `c:\Users\Hiura\Downloads\AIPython\vsl-sign-reader` (không dấu tiếng Việt, không khoảng trắng).
- Python cục bộ và Docker: `Python 3.14` (64-bit), khóa cứng phiên bản `mediapipe`, `scikit-learn`, `numpy`, `joblib` trong `requirements.txt` để file `.joblib` train trên desktop nạp sạch trên laptop và HF Spaces.
- Bắt buộc dùng `mediapipe.tasks.python.vision.HandLandmarker` (không dùng `mp.solutions.hands`).
- Hệ tọa độ đầu vào cho model, CSV và `POST /predict` là **21×3 `hand_world_landmarks`** (mét); `hand_landmarks` (2D) chỉ dùng vẽ khung xương trên canvas.
- Phải đạt đủ **6 yêu cầu tối thiểu** của môn học (AI thật, FastAPI riêng, UI dùng được, `pytest` + số liệu đánh giá, GitHub + README, deploy Docker port `7860` lên Hugging Face Spaces) và chạy offline cục bộ được ở `http://localhost:7860`.
- Không commit `.venv/`, `.env`, `data/raw/`, `data/processed/`, `data/test/`, hoặc file binary `.task` / vendor WASM nặng lên Git.

## Review Focus

1. **Rò rỉ dữ liệu từ ảnh nhân bản Roboflow (`*.rf.<hash>`):** Các bản sao tăng cường offline của cùng một ảnh gốc phải được gom chung 1 `source_id` trước khi chạy `GroupKFold` (kiểm thử ở Task 2 & Task 4).
2. **Tọa độ landmark hỏng, thiếu điểm, toàn số 0 hoặc `NaN`/`Inf`:** `normalize_landmarks` phải báo `ValueError`, còn `POST /predict` phải trả HTTP `422` thay vì chia cho 0 hay lỗi `500` (kiểm thử ở Task 2 & Task 6).
3. **Ảnh upload lỗi hoặc ảnh không có bàn tay ở `POST /predict-image`:** Ảnh hỏng trả HTTP `400`; ảnh hợp lệ nhưng không có bàn tay trả HTTP `200` với `hand_detected: false, letter: null, uncertain: true` (kiểm thử ở Task 6).
4. **LLM mất mạng, timeout (>8s), thiếu API key hoặc chuỗi rỗng ở `POST /format-text`:** Không bao giờ trả `500`; luôn fallback mượt về `raw_text.strip()` với `used_llm: false, provider: "fallback"` (kiểm thử ở Task 5 & Task 6).
5. **Khởi động FastAPI khi chưa có file `models/vsl_model.joblib`:** Server vẫn phải khởi động được để `/health` báo `model_loaded: false` và `/predict` trả HTTP `503` rõ ràng thay vì crash lúc import (kiểm thử ở Task 6).

---

### Task 1: Dựng Khung Dự Án, Git, Môi Trường Python & Tải Tài Nguyên MediaPipe Offline

**Files:**
- Create: `.gitignore`
- Create: `.env.example`
- Create: `requirements.txt`
- Create: `src/vsl/__init__.py`
- Create: `app/__init__.py`
- Create: `scripts/setup_assets.py`
- Create: `docs/phieu-dang-ky-de-tai.md`

**Interfaces:**
- Produces:
  - `requirements.txt` với phiên bản khóa cứng (`mediapipe==1.5.0`, `scikit-learn==1.10.0`, `fastapi`, `uvicorn[standard]`, `python-multipart`, `httpx`, `pydantic`, `numpy`, `pandas`, `matplotlib`, `joblib`, `opencv-python`, `pyyaml`, `pytest`).
  - `scripts/setup_assets.py`: hàm `download_file(url: str, dest: Path) -> Path` và CLI `python scripts/setup_assets.py` tải `static/models/hand_landmarker.task` (từ Google MediaPipe storage) và bộ JS/WASM `@mediapipe/tasks-vision` vào `static/vendor/mediapipe/` để chạy 100% offline.

- [ ] **Step 1: Khởi tạo Git repo và cấu trúc thư mục gốc trong `c:\Users\Hiura\Downloads\AIPython\vsl-sign-reader`**
  - Chạy `git init` trong `c:\Users\Hiura\Downloads\AIPython\vsl-sign-reader`.
  - Tạo `.gitignore` loại trừ `.venv/`, `__pycache__/`, `.pytest_cache/`, `.env`, `data/raw/`, `data/processed/`, `data/test/`, `static/models/*.task`, `static/vendor/`.
  - Tạo `.env.example` chứa `GEMINI_API_KEY=`, `GEMINI_MODEL=gemini-2.5-flash`, `GROQ_API_KEY=`, `GROQ_MODEL=llama-3.1-8b-instant`, `VSL_MODEL_PATH=models/vsl_model.joblib`, `HAND_LANDMARKER_PATH=static/models/hand_landmarker.task`.
  - Tạo `requirements.txt`, `src/vsl/__init__.py`, `app/__init__.py`, `pyproject.toml` (cấu hình `pytest` `pythonpath = ["src", "."]`).

- [ ] **Step 2: Tạo `docs/phieu-dang-ky-de-tai.md` điền sẵn đúng mẫu mục 7 của `danh-muc-de-tai-do-an.md`**
  - Điền đủ 10 mục theo đúng bản thiết kế đã duyệt (Người dùng cụ thể, Dữ liệu VSL công khai + test laptop, Vì sao cần AI, Chỉ số đo chất lượng, Kiến trúc, Kế hoạch 2,5 ngày).

- [ ] **Step 3: Viết `scripts/setup_assets.py`**
  - Tải `hand_landmarker.task` từ `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task` vào `static/models/hand_landmarker.task` (bỏ qua nếu đã tồn tại và >1 MB).
  - Tải bundle JS + WASM của `@mediapipe/tasks-vision@0.10.21` (`vision_bundle.mjs`, `wasm/vision_wasm_internal.js`, `wasm/vision_wasm_internal.wasm`, `wasm/vision_wasm_nosimd_internal.js`, `wasm/vision_wasm_nosimd_internal.wasm`) vào `static/vendor/mediapipe/` (dùng `httpx` theo redirect, in kích thước từng file).

- [ ] **Step 4: Tạo `.venv`, cài thư viện và chạy `setup_assets.py` để xác minh**
  - Run: `python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements.txt; .\.venv\Scripts\python.exe scripts/setup_assets.py`
  - Expected: `pytest --version` chạy OK, `static/models/hand_landmarker.task` tồn tại (~7–8 MB), các file trong `static/vendor/mediapipe/` tồn tại và >0 byte.

- [ ] **Step 5: Commit**
  - `git add .gitignore .env.example requirements.txt pyproject.toml src/vsl/__init__.py app/__init__.py scripts/setup_assets.py docs/`
  - `git commit -m "chore: scaffold project, pinned deps, offline asset setup, and registration draft"`

---

### Task 2: Chuẩn Hóa Điểm Mốc 3D (`hand_world_landmarks`), Tăng Cường Dữ Liệu & Tách `source_id`

**Files:**
- Create: `src/vsl/landmarks.py`
- Create: `tests/test_landmarks.py`

**Interfaces:**
- Produces (`src/vsl/landmarks.py`):
  - `NUM_LANDMARKS = 21`
  - `FEATURE_DIM = 63`
  - `normalize_landmarks(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray` (trả `(63,)`, `float32`; dịch chuyển theo điểm 0 cổ tay, chia cho `max L2 norm`; báo `ValueError` nếu sai shape `(21, 3)`, có `NaN/Inf`, hoặc `scale < 1e-6`).
  - `raw_landmarks_vector(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray` (trả `(63,)`, `float32` không chuẩn hóa; vẫn validate shape `(21, 3)` và hữu hạn).
  - `augment_landmarks(points: np.ndarray, rng: np.random.Generator, num_jitter: int = 2, max_angle_deg: float = 15.0, jitter_std: float = 0.015) -> list[np.ndarray]` (trả danh sách mảng `(21, 3)` gồm bản gốc, bản lật gương `x -> -x`, các bản xoay quanh trục z trong `[-max_angle_deg, +max_angle_deg]` và cộng nhiễu Gaussian; không thay đổi mảng đầu vào).
  - `strip_source_id(filename: str) -> str` (tách tên gốc bằng cách bỏ đuôi mở rộng và hậu tố Roboflow `.rf.<hash>` / `_jpg.rf.<hash>` để chống rò rỉ CV).
  - `square_pad_crop(image: np.ndarray, bbox_xyxy: tuple[int, int, int, int], margin: float = 0.20) -> np.ndarray` (cắt vùng bbox có lề 20%, giữ trong biên ảnh, rồi đệm đen thành hình vuông 1:1 cho MediaPipe).

- [ ] **Step 1: Viết các unit test thất bại trong `tests/test_landmarks.py`**

```python
import numpy as np
import pytest
from vsl.landmarks import (
    FEATURE_DIM,
    augment_landmarks,
    normalize_landmarks,
    raw_landmarks_vector,
    square_pad_crop,
    strip_source_id,
)

def test_normalize_is_translation_and_scale_invariant():
    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    shifted_scaled = (pts + np.array([5.0, -3.0, 2.0])) * 4.5
    v1 = normalize_landmarks(pts)
    v2 = normalize_landmarks(shifted_scaled)
    assert v1.shape == (FEATURE_DIM,)
    assert v1.dtype == np.float32
    np.testing.assert_allclose(v1[:3], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(v1, v2, atol=1e-5)

@pytest.mark.parametrize("bad_pts", [
    np.zeros((21, 3), dtype=np.float32),
    np.ones((20, 3), dtype=np.float32),
    np.full((21, 3), np.nan, dtype=np.float32),
    np.full((21, 3), np.inf, dtype=np.float32),
])
def test_normalize_rejects_degenerate_or_malformed(bad_pts):
    with pytest.raises(ValueError):
        normalize_landmarks(bad_pts)

def test_raw_landmarks_vector_preserves_values():
    pts = np.arange(63, dtype=np.float32).reshape(21, 3)
    raw = raw_landmarks_vector(pts)
    assert raw.shape == (63,)
    np.testing.assert_allclose(raw, pts.reshape(-1))

def test_augment_includes_mirror_and_does_not_mutate_input():
    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    original = pts.copy()
    rng = np.random.default_rng(42)
    variants = augment_landmarks(pts, rng=rng, num_jitter=2)
    np.testing.assert_array_equal(pts, original)
    assert len(variants) >= 4
    mirrored = variants[1]
    centered_orig = pts - pts[0]
    centered_mir = mirrored - mirrored[0]
    np.testing.assert_allclose(centered_mir[:, 0], -centered_orig[:, 0], atol=1e-6)

def test_strip_source_id_groups_roboflow_augmentations():
    assert strip_source_id("A_001_jpg.rf.a1b2c3d4e5.jpg") == "A_001"
    assert strip_source_id("hand-12.rf.998877.png") == "hand-12"
    assert strip_source_id("plain_sample.JPG") == "plain_sample"

def test_square_pad_crop_returns_square_image():
    img = np.full((200, 400, 3), 128, dtype=np.uint8)
    crop = square_pad_crop(img, (50, 20, 150, 180), margin=0.20)
    assert crop.shape[0] == crop.shape[1]
    assert crop.shape[0] >= 160
```

- [ ] **Step 2: Chạy test xác nhận fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_landmarks.py -v`
  - Expected: FAIL (`ModuleNotFoundError: No module named 'vsl.landmarks'`).

- [ ] **Step 3: Cài đặt `src/vsl/landmarks.py`**
  - Viết đúng các hàm theo `Interfaces`; phép lật gương và xoay thực hiện trong tọa độ tương đối quanh cổ tay (`pts - pts[0]`), dùng ma trận xoay 2D `(cos θ, -sin θ; sin θ, cos θ)` trên trục `(x, y)` giữ nguyên `z`.

- [ ] **Step 4: Chạy test xác nhận pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_landmarks.py -v`
  - Expected: 9/9 PASS.

- [ ] **Step 5: Commit**
  - `git add src/vsl/landmarks.py tests/test_landmarks.py`
  - `git commit -m "feat: add 3D world landmark normalization, augmentation, and source_id grouping"`

---

### Task 3: Bộ Đọc Dataset VSL (YOLO & Thư Mục), Kiểm Định (`pose_reference.png`) & Trích Xuất Landmarks CSV

**Files:**
- Create: `src/vsl/dataset.py`
- Create: `src/vsl/mediapipe_extractor.py`
- Create: `scripts/audit_dataset.py`
- Create: `scripts/extract_landmarks.py`
- Create: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `src/vsl/landmarks.py` (`strip_source_id`, `square_pad_crop`).
- Produces (`src/vsl/dataset.py`):
  - `@dataclass class LabeledSample(image_path: Path, label: str, source_id: str, bbox_norm: tuple[float, float, float, float] | None)`
  - `discover_samples(raw_dir: Path, allowed_labels: set[str] | None = None) -> list[LabeledSample]` (tự động nhận diện định dạng YOLO có `data.yaml` + `images/` + `labels/` hoặc định dạng thư mục `<raw_dir>/<label>/*.jpg|png|jpeg`; chuẩn hóa nhãn `.strip().upper()`).
  - `LANDMARK_COLUMNS: list[str]` (`["x0", "y0", "z0", ..., "x20", "y20", "z20"]`).
  - `save_landmarks_csv(rows: list[dict], out_csv: Path) -> None` và `load_landmarks_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]` trả `(points_n_21_3, labels_n, source_ids_n)`.
- Produces (`src/vsl/mediapipe_extractor.py`):
  - `class HandWorldExtractor`: context manager khởi tạo `mediapipe.tasks.python.vision.HandLandmarker` ở `RunningMode.IMAGE` từ `model_path: Path`, hàm `extract_from_bgr(bgr_image: np.ndarray) -> np.ndarray | None` trả mảng `(21, 3)` từ `result.hand_world_landmarks[0]` (hoặc `None` nếu không phát hiện tay).
- Produces (CLI scripts):
  - `python scripts/audit_dataset.py --raw-dir data/raw --out-grid reports/pose_reference.png`
  - `python scripts/extract_landmarks.py --raw-dir data/raw --out-csv data/processed/train_landmarks.csv --model-path static/models/hand_landmarker.task`

- [ ] **Step 1: Viết unit test thất bại trong `tests/test_dataset.py`**

```python
from pathlib import Path
import numpy as np
from vsl.dataset import discover_samples, load_landmarks_csv, save_landmarks_csv

def test_discover_samples_folder_layout(tmp_path: Path):
    for label in ["a", "B"]:
        d = tmp_path / label
        d.mkdir()
        (d / f"{label}_01_jpg.rf.abc123.jpg").write_bytes(b"fake")
    samples = discover_samples(tmp_path)
    assert {s.label for s in samples} == {"A", "B"}
    assert all(s.bbox_norm is None for s in samples)
    assert {s.source_id for s in samples} == {"a_01", "B_01"}

def test_discover_samples_yolo_layout(tmp_path: Path):
    (tmp_path / "data.yaml").write_text("names: ['A', 'B']\n", encoding="utf-8")
    (tmp_path / "train" / "images").mkdir(parents=True)
    (tmp_path / "train" / "labels").mkdir(parents=True)
    (tmp_path / "train" / "images" / "img1.rf.xyz.jpg").write_bytes(b"fake")
    (tmp_path / "train" / "labels" / "img1.rf.xyz.txt").write_text("1 0.5 0.5 0.4 0.6\n", encoding="utf-8")
    samples = discover_samples(tmp_path)
    assert len(samples) == 1
    assert samples[0].label == "B"
    assert samples[0].source_id == "img1"
    assert samples[0].bbox_norm == (0.5, 0.5, 0.4, 0.6)

def test_landmarks_csv_roundtrip(tmp_path: Path):
    pts = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    row = {"label": "A", "source_id": "src1"}
    for i in range(21):
        row[f"x{i}"], row[f"y{i}"], row[f"z{i}"] = map(float, pts[i])
    csv_path = tmp_path / "landmarks.csv"
    save_landmarks_csv([row], csv_path)
    loaded_pts, labels, src_ids = load_landmarks_csv(csv_path)
    assert loaded_pts.shape == (1, 21, 3)
    assert list(labels) == ["A"]
    assert list(src_ids) == ["src1"]
    np.testing.assert_allclose(loaded_pts[0], pts, atol=1e-6)
```

- [ ] **Step 2: Chạy test xác nhận fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Cài đặt `src/vsl/dataset.py`, `src/vsl/mediapipe_extractor.py`, `scripts/audit_dataset.py` và `scripts/extract_landmarks.py`**
  - `discover_samples`: hỗ trợ `data.yaml` có `names` dạng list hoặc dict `{0: 'A', ...}`, quét các thư mục con `train/`, `valid/`, `test/` (hoặc trực tiếp `images/`).
  - `audit_dataset.py`: in bảng thống kê số ảnh theo lớp, cảnh báo lớp có <20 ảnh, vẽ lưới ảnh mẫu `reports/pose_reference.png` (matplotlib) để người dùng nhìn đúng dáng tay VSL.
  - `extract_landmarks.py`: nếu có `bbox_norm`, chuyển sang `xyxy` theo kích thước ảnh rồi gọi `square_pad_crop(..., margin=0.20)` trước khi gọi `HandWorldExtractor.extract_from_bgr`; ghi log tỷ lệ phát hiện bàn tay theo từng lớp và lưu `data/processed/train_landmarks.csv`.

- [ ] **Step 4: Chạy test xác nhận pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v`
  - Expected: 3/3 PASS.

- [ ] **Step 5: Commit**
  - `git add src/vsl/dataset.py src/vsl/mediapipe_extractor.py scripts/audit_dataset.py scripts/extract_landmarks.py tests/test_dataset.py`
  - `git commit -m "feat: add VSL dataset discovery, pose reference audit, and 3D MediaPipe extraction"`

---

### Task 4: Huấn Luyện So Sánh 4 Mô Hình, Thí Nghiệm Ablation, Chọn Ngưỡng CV & Xuất Bundle (`scripts/train.py`)

**Files:**
- Create: `src/vsl/modeling.py`
- Create: `scripts/train.py`
- Create: `tests/test_modeling.py`

**Interfaces:**
- Consumes: `src/vsl/landmarks.py` (`normalize_landmarks`, `raw_landmarks_vector`, `augment_landmarks`), `src/vsl/dataset.py` (`load_landmarks_csv`).
- Produces (`src/vsl/modeling.py`):
  - `FEATURE_VERSION = "world_wrist_l2_v1"`
  - `THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)`
  - `build_candidate_models(random_state: int = 42) -> dict[str, BaseEstimator]` (4 model: `"knn"`, `"random_forest"`, `"svm_rbf"`, `"mlp"` với cấu hình đúng spec; bọc `StandardScaler` trong `Pipeline` cho `knn`, `svm_rbf`, `mlp`).
  - `run_grouped_cv(points: np.ndarray, labels: np.ndarray, source_ids: np.ndarray, mode: Literal["raw", "normalized", "normalized_augmented"], n_splits: int = 5, random_state: int = 42) -> tuple[pd.DataFrame, dict[str, np.ndarray]]` (tự động kẹp `n_splits = min(n_splits, len(np.unique(source_ids)))`; **chỉ augment bên trong tập train của từng fold**; trả bảng điểm CV `model, accuracy, macro_f1` và xác suất out-of-fold theo từng model).
  - `compute_threshold_curve(y_true: np.ndarray, probs: np.ndarray, classes: list[str], thresholds: Sequence[float] = THRESHOLDS) -> pd.DataFrame` (cột `threshold, accepted_rate, abstention_rate, accepted_accuracy, overall_accuracy`).
  - `select_default_threshold(curve_df: pd.DataFrame, fallback: float = 0.70) -> float` (chọn ngưỡng có `accepted_rate >= 0.70` đạt `accepted_accuracy` cao nhất, mặc định `0.70` nếu không có).
  - `save_model_bundle(bundle_path: Path, labels_path: Path, model: BaseEstimator, classes: list[str], model_name: str, default_threshold: float, cv_macro_f1: float) -> None`
- Produces (CLI `scripts/train.py`):
  - `python scripts/train.py --train-csv data/processed/train_landmarks.csv [--extra-train-csv ...] --models-dir models --reports-dir reports`
  - Xuất: `models/vsl_model.joblib`, `models/ablation_models.joblib`, `models/labels.json`, `reports/cv_model_comparison.csv`, `reports/cv_ablation.csv`, `reports/cv_threshold_curve.csv`.

- [ ] **Step 1: Viết unit test thất bại trong `tests/test_modeling.py`**

```python
from pathlib import Path
import joblib
import numpy as np
from vsl.modeling import (
    FEATURE_VERSION,
    build_candidate_models,
    compute_threshold_curve,
    run_grouped_cv,
    save_model_bundle,
)

def _synthetic_landmark_data():
    rng = np.random.default_rng(7)
    points, labels, source_ids = [], [], []
    classes = ["A", "B", "C"]
    for c_idx, cls in enumerate(classes):
        base = np.zeros((21, 3), dtype=np.float32)
        base[1:, 0] = np.linspace(0.01, 0.1, 20)
        base[1:, 1] = (c_idx - 1) * 0.08
        for g in range(6):
            for copy in range(2):  # 2 copies share one source_id
                pts = base + rng.normal(0, 0.003, size=(21, 3)).astype(np.float32)
                points.append(pts)
                labels.append(cls)
                source_ids.append(f"{cls}_src_{g}")
    return np.stack(points), np.array(labels), np.array(source_ids)

def test_grouped_cv_compares_four_models_without_leakage():
    pts, y, groups = _synthetic_landmark_data()
    df, oof = run_grouped_cv(pts, y, groups, mode="normalized_augmented", n_splits=3)
    assert set(df["model"]) == set(build_candidate_models().keys())
    assert (df["macro_f1"] > 0.85).all()
    assert oof["svm_rbf"].shape == (len(y), 3)

def test_threshold_curve_monotone_abstention():
    y = np.array(["A", "B", "A", "B"])
    probs = np.array([
        [0.95, 0.05],
        [0.40, 0.60],
        [0.80, 0.20],
        [0.55, 0.45],
    ])
    curve = compute_threshold_curve(y, probs, ["A", "B"])
    assert list(curve["threshold"]) == [0.50, 0.60, 0.70, 0.80, 0.90]
    assert curve["abstention_rate"].is_monotonic_increasing

def test_save_model_bundle_writes_joblib_and_labels_json(tmp_path: Path):
    model = build_candidate_models()["knn"]
    X = np.random.default_rng(0).normal(size=(10, 63)).astype(np.float32)
    y = np.array(["A"] * 5 + ["B"] * 5)
    model.fit(X, y)
    bundle_p = tmp_path / "vsl_model.joblib"
    labels_p = tmp_path / "labels.json"
    save_model_bundle(bundle_p, labels_p, model, ["A", "B"], "knn", 0.70, 0.95)
    loaded = joblib.load(bundle_p)
    assert loaded["feature_version"] == FEATURE_VERSION
    assert loaded["classes"] == ["A", "B"]
    assert labels_p.exists()
```

- [ ] **Step 2: Chạy test xác nhận fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_modeling.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Cài đặt `src/vsl/modeling.py` và `scripts/train.py`**
  - Dùng `StratifiedGroupKFold(n_splits=n_splits)` (fallback sang `GroupKFold` nếu số nhóm quá ít) để giữ phân bố lớp đều mà vẫn đảm bảo tuyệt đối cùng `source_id` không nằm ở cả 2 bên train/val.
  - `scripts/train.py` xuất đầy đủ 3 file CSV báo cáo CV và 3 file trong `models/`.

- [ ] **Step 4: Chạy test xác nhận pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_modeling.py -v`
  - Expected: 3/3 PASS.

- [ ] **Step 5: Commit**
  - `git add src/vsl/modeling.py scripts/train.py tests/test_modeling.py`
  - `git commit -m "feat: add grouped CV training, 4-model comparison, ablation, and model bundle export"`

---

### Task 5: Schemas, Inference Wrapper (`predictor.py`) & LLM Khôi Phục Dấu Tiếng Việt (`llm_formatter.py`)

**Files:**
- Create: `app/schemas.py`
- Create: `app/predictor.py`
- Create: `app/llm_formatter.py`
- Create: `tests/test_predictor.py`
- Create: `tests/test_llm_formatter.py`

**Interfaces:**
- Consumes: `src/vsl/landmarks.py` (`normalize_landmarks`), `models/vsl_model.joblib` schema từ Task 4.
- Produces (`app/schemas.py`):
  - `TopPrediction(letter: str, confidence: float)`
  - `PredictRequest(landmarks: list[list[float]], threshold: float | None = None)` (Pydantic validator kiểm tra đúng 21 điểm × 3 số hữu hạn, `threshold` trong `[0.0, 1.0]`).
  - `PredictResponse(letter: str | None, uncertain: bool, confidence: float, threshold: float, top3: list[TopPrediction], latency_ms: float)`
  - `PredictImageResponse(PredictResponse + hand_detected: bool)`
  - `FormatTextRequest(raw_text: str)` và `FormatTextResponse(raw_text: str, formatted_text: str, used_llm: bool, provider: Literal["gemini", "groq", "fallback"], note: str | None = None)`
  - `HealthResponse(status: str, model_loaded: bool, model_name: str | None, num_classes: int, classes: list[str], default_threshold: float, llm_provider: Literal["gemini", "groq", "fallback"])`
- Produces (`app/predictor.py`):
  - `class VSLPredictor`: `load(model_path: Path) -> VSLPredictor`, thuộc tính `classes`, `model_name`, `default_threshold`, hàm `predict_landmarks(landmarks: Sequence[Sequence[float]], threshold: float | None = None) -> PredictResponse`.
- Produces (`app/llm_formatter.py`):
  - `detect_llm_provider() -> Literal["gemini", "groq", "fallback"]` (ưu tiên `GEMINI_API_KEY`, sau đó `GROQ_API_KEY`, cuối cùng `"fallback"`).
  - `async def format_vietnamese_text(raw_text: str, timeout_s: float = 8.0, client: httpx.AsyncClient | None = None) -> FormatTextResponse`.

- [ ] **Step 1: Viết unit test thất bại trong `tests/test_predictor.py` và `tests/test_llm_formatter.py`**

```python
# tests/test_predictor.py
from pathlib import Path
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from app.predictor import VSLPredictor
from vsl.landmarks import normalize_landmarks
from vsl.modeling import save_model_bundle

def test_predictor_returns_top3_and_respects_threshold(tmp_path: Path):
    rng = np.random.default_rng(1)
    pts_a = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    pts_b = pts_a.copy(); pts_b[1:, 1] *= -1
    X = np.stack([normalize_landmarks(pts_a)] * 5 + [normalize_landmarks(pts_b)] * 5)
    y = np.array(["A"] * 5 + ["B"] * 5)
    clf = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    bundle_p = tmp_path / "m.joblib"
    save_model_bundle(bundle_p, tmp_path / "labels.json", clf, ["A", "B"], "knn", 0.70, 1.0)

    pred = VSLPredictor.load(bundle_p)
    res_high = pred.predict_landmarks(pts_a.tolist(), threshold=0.70)
    assert res_high.letter == "A" and res_high.uncertain is False
    assert len(res_high.top3) == 2 and res_high.top3[0].letter == "A"

    res_uncertain = pred.predict_landmarks((pts_a * 0.5 + pts_b * 0.5).tolist(), threshold=0.99)
    assert res_uncertain.uncertain is True and res_uncertain.letter is None
```

```python
# tests/test_llm_formatter.py
import asyncio
import httpx
from app.llm_formatter import format_vietnamese_text

def test_format_fallback_when_no_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    res = asyncio.run(format_vietnamese_text("  XIN CHAO  "))
    assert res.formatted_text == "XIN CHAO"
    assert res.used_llm is False
    assert res.provider == "fallback"

def test_format_empty_string_returns_empty(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    res = asyncio.run(format_vietnamese_text("   "))
    assert res.formatted_text == ""
    assert res.used_llm is False

def test_format_groq_success_and_timeout_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "Xin chào"}}]})

    async def run_ok():
        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as c:
            return await format_vietnamese_text("XIN CHAO", client=c)

    res = asyncio.run(run_ok())
    assert res.used_llm is True and res.provider == "groq" and res.formatted_text == "Xin chào"

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    async def run_timeout():
        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as c:
            return await format_vietnamese_text("XIN CHAO", client=c)

    res2 = asyncio.run(run_timeout())
    assert res2.used_llm is False and res2.provider == "fallback" and res2.formatted_text == "XIN CHAO"
```

- [ ] **Step 2: Chạy test xác nhận fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_predictor.py tests/test_llm_formatter.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Cài đặt `app/schemas.py`, `app/predictor.py` và `app/llm_formatter.py`**
  - Prompt tiếng Việt chuẩn: `"Khôi phục dấu tiếng Việt và sửa lỗi đánh vần nhẹ cho chuỗi chữ cái thủ ngữ sau. Không thêm ý mới, không giải thích, chỉ trả về duy nhất câu tiếng Việt đã sửa."`
  - Dùng `httpx.AsyncClient(timeout=timeout_s)` gọi Gemini REST (`generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`) hoặc Groq OpenAI-compatible REST (`api.groq.com/openai/v1/chat/completions`), bắt mọi `Exception` để fallback an toàn.

- [ ] **Step 4: Chạy test xác nhận pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_predictor.py tests/test_llm_formatter.py -v`
  - Expected: 4/4 PASS.

- [ ] **Step 5: Commit**
  - `git add app/schemas.py app/predictor.py app/llm_formatter.py tests/test_predictor.py tests/test_llm_formatter.py`
  - `git commit -m "feat: add VSLPredictor inference wrapper and resilient Vietnamese LLM formatter"`

---

### Task 6: FastAPI Backend Tách Rời (`app/main.py`) & Bộ Test API

**Files:**
- Create: `app/main.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes: `app/schemas.py`, `app/predictor.py` (`VSLPredictor`), `app/llm_formatter.py` (`detect_llm_provider`, `format_vietnamese_text`), `src/vsl/mediapipe_extractor.py` (`HandWorldExtractor`).
- Produces (`app/main.py`):
  - `create_app(model_path: Path | None = None, landmarker_path: Path | None = None, extractor: Any | None = None) -> FastAPI` (cho phép inject model/extractor giả trong test mà vẫn giữ `app = create_app()` ở cấp module cho `uvicorn app.main:app`).
  - Endpoints: `GET /health`, `POST /predict`, `POST /predict-image`, `POST /format-text`, và `GET /` phục vụ `static/index.html` (+ mount `/static` nếu thư mục `static/` tồn tại).

- [ ] **Step 1: Viết API test thất bại trong `tests/test_api.py`**

```python
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient
from sklearn.neighbors import KNeighborsClassifier
from app.main import create_app
from vsl.landmarks import normalize_landmarks
from vsl.modeling import save_model_bundle

class _StubExtractor:
    def __init__(self, pts): self.pts = pts
    def extract_from_bgr(self, img): return self.pts

def _make_model(tmp_path: Path):
    pts_a = np.arange(63, dtype=np.float32).reshape(21, 3) * 0.01
    pts_b = pts_a.copy(); pts_b[1:, 1] *= -1
    X = np.stack([normalize_landmarks(pts_a)] * 5 + [normalize_landmarks(pts_b)] * 5)
    y = np.array(["A"] * 5 + ["B"] * 5)
    clf = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    p = tmp_path / "vsl_model.joblib"
    save_model_bundle(p, tmp_path / "labels.json", clf, ["A", "B"], "knn", 0.70, 1.0)
    return p, pts_a

def test_missing_model_starts_cleanly_and_returns_503(tmp_path: Path):
    client = TestClient(create_app(model_path=tmp_path / "does_not_exist.joblib"))
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["model_loaded"] is False
    pts = (np.arange(63).reshape(21, 3) * 0.01).tolist()
    r = client.post("/predict", json={"landmarks": pts})
    assert r.status_code == 503

def test_predict_valid_and_malformed_422(tmp_path: Path):
    model_p, pts_a = _make_model(tmp_path)
    client = TestClient(create_app(model_path=model_p))
    assert client.get("/health").json()["model_loaded"] is True
    r_ok = client.post("/predict", json={"landmarks": pts_a.tolist()})
    assert r_ok.status_code == 200 and r_ok.json()["letter"] == "A"
    r_bad = client.post("/predict", json={"landmarks": [[0.0, 0.0, 0.0]] * 5})
    assert r_bad.status_code == 422

def test_predict_image_invalid_no_hand_and_valid(tmp_path: Path):
    model_p, pts_a = _make_model(tmp_path)
    _, png = cv2.imencode(".png", np.zeros((64, 64, 3), dtype=np.uint8))

    c_none = TestClient(create_app(model_path=model_p, extractor=_StubExtractor(None)))
    r_bad = c_none.post("/predict-image", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert r_bad.status_code == 400
    r_no = c_none.post("/predict-image", files={"file": ("empty.png", png.tobytes(), "image/png")})
    assert r_no.status_code == 200 and r_no.json()["hand_detected"] is False and r_no.json()["uncertain"] is True

    c_ok = TestClient(create_app(model_path=model_p, extractor=_StubExtractor(pts_a)))
    r_ok = c_ok.post("/predict-image", files={"file": ("hand.png", png.tobytes(), "image/png")})
    assert r_ok.status_code == 200 and r_ok.json()["hand_detected"] is True and r_ok.json()["letter"] == "A"

def test_format_text_endpoint_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = TestClient(create_app(model_path=tmp_path / "none.joblib"))
    r = client.post("/format-text", json={"raw_text": "XIN CHAO"})
    assert r.status_code == 200 and r.json()["provider"] == "fallback"
```

- [ ] **Step 2: Chạy test xác nhận fail**
  - Run: `.\.venv\Scripts\python.exe -m pytest tests/test_api.py -v`
  - Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Cài đặt `app/main.py`**
  - Bật `CORSMiddleware(allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])`.
  - Tải `VSLPredictor` nếu `model_path.exists()` (nếu không thì ghi log cảnh báo và đặt `predictor = None` để `/health` vẫn hoạt động và `/predict` trả `503`).
  - Khởi tạo lazy `HandWorldExtractor` khi gọi `/predict-image` (nếu chưa inject `extractor`), khóa `threading.Lock` khi gọi MediaPipe từ nhiều request đồng thời.
  - Bắt `ValueError` từ `normalize_landmarks` trả HTTP `422`.

- [ ] **Step 4: Chạy toàn bộ bộ test xác nhận pass**
  - Run: `.\.venv\Scripts\python.exe -m pytest -v`
  - Expected: Tất cả test ở Tasks 2–6 PASS 100%.

- [ ] **Step 5: Commit**
  - `git add app/main.py tests/test_api.py`
  - `git commit -m "feat: add decoupled FastAPI backend with health, predict, predict-image, and format-text"`

---

### Task 7: Giao Diện Web HTML/JS Tối Giản Chạy Offline & Máy Trạng Thái Giữ Chữ (`static/`)

**Files:**
- Create: `static/word_builder.js`
- Create: `static/app.js`
- Create: `static/index.html`
- Create: `static/style.css`

**Interfaces:**
- Consumes: `GET /health`, `POST /predict`, `POST /predict-image`, `POST /format-text`; tài nguyên cục bộ `static/vendor/mediapipe/vision_bundle.mjs`, `static/vendor/mediapipe/wasm`, `static/models/hand_landmarker.task` (kèm CDN dự phòng).
- Produces (`static/word_builder.js`):
  - `export class WordBuilder` với `constructor({ holdMs = 800, rearmNoHandMs = 400, sameLetterCooldownMs = 1200 })`, hàm `update({ letter, uncertain, handDetected, nowMs }) -> { committedLetter: string | null, candidate: string | null, progress: number, statusText: string }`, và `appendSpace()`, `backspace()`, `clear()`, `getText()`.

- [ ] **Step 1: Tạo `static/word_builder.js` cài đặt đúng máy trạng thái hold-to-commit**
  - Giữ ổn định `letter` (`uncertain === false`) trong `holdMs` (mặc định `800ms`) → commit đúng 1 ký tự vào `rawText`, sau đó khóa ký tự đó cho tới khi không thấy tay `>= 400ms`, đổi sang chữ khác, hoặc qua `1200ms` cooldown.
  - Nếu `uncertain === true` → reset tiến trình, `statusText = "Không chắc chắn"`; nếu `!handDetected` → `statusText = "Không thấy bàn tay"`.

- [ ] **Step 2: Tạo `static/index.html` và `static/style.css`**
  - Bố cục gọn 2 cột: trái là `<video>` ẩn + `<canvas>` lật gương vẽ khung xương 30 FPS + nút Bật/Tắt Camera; phải là Chữ nhận diện lớn + Độ tin cậy + Thanh tiến trình Hold-to-Commit + Top-3 + thanh trượt chỉnh `Ngưỡng tin cậy (0.70)` và `Thời gian giữ (800ms)`.
  - Bên dưới: hộp `Văn bản thô`, hàng nút `[Space] [Backspace] [Clear] [Format Vietnamese] [Đọc to (Speak)]`, hộp `Tiếng Việt sau khi thêm dấu`, và khu vực nhỏ `Kiểm thử bằng ảnh tải lên` gọi `POST /predict-image`.

- [ ] **Step 3: Tạo `static/app.js`**
  - Tải `@mediapipe/tasks-vision` ưu tiên từ `/static/vendor/mediapipe/vision_bundle.mjs` (offline 100%), nếu lỗi mới thử CDN `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21`, nếu vẫn lỗi tự bật chế độ dự phòng gửi snapshot định kỳ lên `POST /predict-image`.
  - Ở chế độ MediaPipe trình duyệt: vẽ 21 điểm + đoạn nối bằng `result.landmarks[0]`, gửi `result.worldLandmarks[0]` tới `POST /predict` mỗi `150ms` với cờ `inFlight` chống chồng request.
  - Bắt phím tắt `Space` và `Backspace` (chỉ khi không đang gõ trong input), kết nối `window.speechSynthesis` (giọng `vi-VN`) cho nút `Đọc to`.

- [ ] **Step 4: Kiểm tra khởi chạy cục bộ bằng trình duyệt / curl**
  - Run: khởi động `uvicorn app.main:app --host 127.0.0.1 --port 7860`, kiểm tra `GET http://127.0.0.1:7860/` trả HTTP `200` và `GET http://127.0.0.1:7860/health` trả JSON hợp lệ.

- [ ] **Step 5: Commit**
  - `git add static/word_builder.js static/app.js static/index.html static/style.css`
  - `git commit -m "feat: add offline-safe minimal HTML/JS webcam UI and hold-to-commit word builder"`

---

### Task 8: Công Cụ Quay Tập Test Laptop, Đánh Giá Độc Lập (`evaluate.py`), Dockerfile & README Triển Khai

**Files:**
- Create: `scripts/collect_landmarks.py`
- Create: `scripts/evaluate.py`
- Create: `Dockerfile`
- Create: `README.md`

**Interfaces:**
- Consumes: `src/vsl/mediapipe_extractor.py`, `src/vsl/dataset.py`, `src/vsl/landmarks.py`, `models/vsl_model.joblib`, `models/ablation_models.joblib`, `models/labels.json`.
- Produces:
  - `python scripts/collect_landmarks.py --labels-json models/labels.json --output data/test/laptop_test_landmarks.csv --session-id laptop_eval_1 --samples-per-class 15` (cửa sổ OpenCV hiện chữ mục tiêu, nhấn `c` hoặc giữ phím để thu `hand_world_landmarks`, nhấn `n` chuyển chữ, `q` thoát & lưu).
  - `python scripts/evaluate.py --test-csv data/test/laptop_test_landmarks.csv --models-dir models --reports-dir reports` -> tạo `reports/laptop_evaluation_summary.json`, `reports/laptop_confusion_matrix.png`, `reports/laptop_ablation_comparison.csv`, `reports/laptop_threshold_curve.csv`.
  - `Dockerfile`: base `python:3.14-slim`, cài `libglib2.0-0 libgl1` (hoặc lib tối thiểu cho OpenCV headless), `pip install -r requirements.txt`, chạy `python scripts/setup_assets.py`, `EXPOSE 7860`, `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]`.
  - `README.md`: header YAML cho Hugging Face Spaces (`sdk: docker`, `app_port: 7860`), hướng dẫn chạy Windows desktop/laptop, quy trình train/evaluate, bảng chỉ số thực tế và link Swagger `/docs`.

- [ ] **Step 1: Cài đặt `scripts/collect_landmarks.py` và `scripts/evaluate.py`**
  - `collect_landmarks.py`: lật gương khung hiển thị OpenCV (`cv2.flip(frame, 1)`), vẽ nhắc nhở góc/ánh sáng, chỉ lưu khung khi MediaPipe phát hiện đúng 1 bàn tay, gắn `source_id = f"{session_id}_{label}"`.
  - `evaluate.py`: chấm `vsl_model.joblib` và 3 bản trong `ablation_models.joblib` trên `test_csv`, tính Accuracy, Macro-F1, F1 từng lớp, Top-5 cặp nhầm lẫn nhiều nhất, độ trễ suy luận trung bình (`time.perf_counter()` trên 100 mẫu), vẽ `laptop_confusion_matrix.png` và lưu JSON + CSV.

- [ ] **Step 2: Viết `Dockerfile` và `README.md`**
  - Đảm bảo `README.md` có đầy đủ hướng dẫn từng lệnh cho giảng viên chạy lại trên Windows (yêu cầu tối thiểu số 5) và hướng dẫn đẩy lên Hugging Face Spaces Docker (yêu cầu tối thiểu số 6).

- [ ] **Step 3: Kiểm thử đầu-cuối (smoke test `evaluate.py` trên dữ liệu giả lập + chạy toàn bộ `pytest`)**
  - Run: `.\.venv\Scripts\python.exe -m pytest -v`
  - Expected: Toàn bộ test PASS 100%, không lỗi import ở bất kỳ script nào (`python scripts/audit_dataset.py --help`, `python scripts/extract_landmarks.py --help`, `python scripts/train.py --help`, `python scripts/collect_landmarks.py --help`, `python scripts/evaluate.py --help`).

- [ ] **Step 4: Commit**
  - `git add scripts/collect_landmarks.py scripts/evaluate.py Dockerfile README.md`
  - `git commit -m "feat: add laptop test capture, held-out evaluator, Dockerfile, and deployment README"`

---

## Quy Trình Chạy Thực Tế Để Kịp Thứ Tư (Sau Khi Code Xong 8 Tasks)

1. **Tải bộ dữ liệu VSL công khai** (Roboflow Universe *Viet Nam Sign Language Detection* hoặc Kaggle VSL alphabet) giải nén vào `data/raw/`.
2. Chạy `python scripts/audit_dataset.py` → mở `reports/pose_reference.png` xem đúng dáng tay từng chữ.
3. Chạy `python scripts/extract_landmarks.py` → trích xuất `data/processed/train_landmarks.csv`.
4. Chạy `python scripts/train.py` (trên máy bàn) → xuất `models/vsl_model.joblib` + bảng so sánh 4 model & ablation.
5. Chạy thử local `uvicorn app.main:app --port 7860` → mở `http://localhost:7860` test trực tiếp camera trước laptop.
6. Quay tập test độc lập bằng `python scripts/collect_landmarks.py` → chạy `python scripts/evaluate.py` lấy bảng số liệu & confusion matrix cho báo cáo.
7. Push lên GitHub + tạo Hugging Face Space (chọn SDK = **Docker**, đẩy repo lên, thêm `GEMINI_API_KEY` hoặc `GROQ_API_KEY` vào Space Secrets nếu muốn bật LLM online).
