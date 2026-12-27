---
title: VSL Live Fingerspelling Reader
emoji: 🤟
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# VSL Live Fingerspelling Reader

Hệ thống đọc chữ cái **Ngôn ngữ Ký hiệu Việt Nam (VSL)** theo thời gian thực qua camera trước laptop, kết hợp **MediaPipe HandLandmarker 3D (`hand_world_landmarks`)**, bộ phân loại **`scikit-learn`** chống rò rỉ dữ liệu, giao diện web HTML/JS chạy offline cục bộ, và tầng **LLM (Gemini/Groq)** tùy chọn để khôi phục dấu tiếng Việt.

---

## 1. Bài toán & Người dùng cụ thể

- **Người dùng mục tiêu:** Sinh viên, người mới học VSL hoặc nhân viên tiếp tân/dịch vụ (người nghe) cần đọc tên riêng, địa chỉ hoặc từ ngắn được đánh vần bằng chữ cái tĩnh VSL qua webcam laptop.
- **Lý do dùng AI:** Hình dạng bàn tay thay đổi liên tục theo kích thước tay từng người, góc nghiêng camera, độ xoay cổ tay và ánh sáng phòng. Mô hình học máy trên **21×3 tọa độ khung xương 3D chuẩn hóa theo cổ tay** giúp nhận diện ổn định hơn nhiều so với luật cố định hoặc phân loại trực tiếp trên pixel nền.

---

## 2. Kiến trúc hệ thống & Tính năng nổi bật

```text
Webcam Laptop (~30 FPS) / Ảnh tải lên
        │
        ▼
MediaPipe HandLandmarker (Tasks Vision API)
  ├─ 21 điểm 2D -> vẽ khung xương trên <canvas> lật gương
  └─ 21×3 hand_world_landmarks (mét)
        │
        ▼
Chuẩn hóa bất biến vị trí & tỷ lệ (wrist origin + max L2 norm)
        │
        ▼
FastAPI Backend (cổng 7860) — scikit-learn model (vsl_model.joblib)
  ├─ Ngưỡng tin cậy (mặc định 0.70, hiện "Không chắc chắn" khi thấp hơn)
  └─ Top-3 ứng viên & độ trễ suy luận (ms)
        │
        ▼
Word Builder (Hold-to-Commit)
  ├─ Giữ ổn định 800 ms để chốt chữ, chống lặp "AAAA"
  ├─ Phím tắt: Space, Backspace, Clear, Speak (speechSynthesis)
  └─ Tùy chọn gọi POST /format-text (Gemini / Groq) khôi phục dấu tiếng Việt
```

- **Chạy offline khi thuyết trình:** `scripts/setup_assets.py` tải sẵn `hand_landmarker.task` và gói JS/WASM `@mediapipe/tasks-vision` vào `static/models/` và `static/vendor/mediapipe/`, nên `http://localhost:7860` hoạt động ngay cả khi mất mạng.
- **Dự phòng an toàn mọi tình huống:** Nếu trình duyệt lỗi WASM có thể chuyển sang `POST /predict-image`; nếu thiếu API key LLM, mất mạng hoặc timeout thì `/format-text` luôn trả về văn bản gốc kèm `provider: "fallback"` (không bao giờ lỗi 500).
- **Đồng nhất tuyệt đối môi trường:** Khóa phiên bản `Python 3.14`, `mediapipe==1.5.0`, `scikit-learn==1.10.0`, `numpy==2.5.5`, `joblib==1.6.0` giữa máy bàn, laptop và Docker (`python:3.14-slim`).

---

## 3. Cài đặt & Chạy cục bộ trên Windows (PowerShell)

Yêu cầu: **Python 3.14 (64-bit)** và Git.

```powershell
git clone <url-repo-cua-ban>
cd vsl-sign-reader

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Tải sẵn tài nguyên MediaPipe để chạy offline
python scripts/setup_assets.py

# (Tùy chọn) Tạo file .env nếu muốn bật khôi phục dấu tiếng Việt bằng LLM
Copy-Item .env.example .env
# Mở .env và điền GEMINI_API_KEY hoặc GROQ_API_KEY

# Khởi chạy FastAPI + giao diện web (nạp .env qua --env-file vì app không tự đọc .env)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --env-file .env --host 0.0.0.0 --port 7860

# Hoặc chạy ở chế độ fallback (không cần file .env / không gọi LLM)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860

# Hoặc truyền biến môi trường trực tiếp trong phiên PowerShell hiện tại
$env:GEMINI_API_KEY = "your-api-key"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Truy cập:
- Giao diện web: `http://localhost:7860`
- Tài liệu API tương tác (Swagger UI): `http://localhost:7860/docs`

> Lưu ý: Nếu chưa có `models/vsl_model.joblib`, server vẫn khởi động thành công để kiểm tra `/health` (`model_loaded: false`) và `/docs`, còn `/predict` sẽ trả HTTP `503`.

---

## 4. Quy trình dữ liệu, Huấn luyện (Desktop) & Đánh giá độc lập (Laptop)

Pipeline tách riêng hoàn toàn tập train công khai và tập test camera trước laptop để tránh rò rỉ dữ liệu (**grouped CV theo `source_id`** đã cắt hậu tố tăng cường Roboflow `*.rf.<hash>`).

### Bước 1 — Kiểm tra tập dữ liệu thô (`data/raw/`)

Hỗ trợ cả định dạng YOLO (`data.yaml` + `images/` + `labels/`) lẫn định dạng thư mục theo từng lớp (`<chữ_cái>/<ảnh>.jpg`):

```powershell
.\.venv\Scripts\python.exe scripts/audit_dataset.py `
  --raw-dir data/raw `
  --out-grid reports/pose_reference.png `
  --min-samples-warn 20
```

### Bước 2 — Trích xuất `hand_world_landmarks` (21×3 mét)

```powershell
.\.venv\Scripts\python.exe scripts/extract_landmarks.py `
  --raw-dir data/raw `
  --out-csv data/processed/train_landmarks.csv `
  --model-path static/models/hand_landmarker.task `
  --margin 0.20 `
  --min-confidence 0.5
```

### Bước 3 — Huấn luyện, so sánh 4 thuật toán & Ablation (Desktop)

So sánh `KNN`, `RandomForest`, `SVM (RBF, CalibratedClassifierCV)`, và `MLP` qua `StratifiedGroupKFold` / `GroupKFold` 5-fold; chạy thí nghiệm ablation 3 mức (`raw`, `normalized`, `normalized_augmented`); chọn ngưỡng tin cậy trên out-of-fold CV và xuất bundle:

```powershell
.\.venv\Scripts\python.exe scripts/train.py `
  --train-csv data/processed/train_landmarks.csv `
  --models-dir models `
  --reports-dir reports `
  --n-splits 5 `
  --random-state 42
```

Đầu ra:
- `models/vsl_model.joblib`, `models/ablation_models.joblib`, `models/labels.json`
- `reports/cv_model_comparison.csv`, `reports/cv_ablation.csv`, `reports/cv_threshold_curve.csv`

*(Chuyển sang laptop: chỉ cần copy thư mục `models/` — vài MB — sang máy laptop là chạy demo ngay.)*

### Bước 4 — Quay tập kiểm thử riêng trên camera trước laptop

Mở webcam lật gương và thu mẫu `hand_world_landmarks` theo từng chữ cái (đối chiếu với `reports/pose_reference.png`):

```powershell
.\.venv\Scripts\python.exe scripts/collect_landmarks.py `
  --labels-json models/labels.json `
  --output data/test/laptop_test_landmarks.csv `
  --session-id laptop_eval_1 `
  --samples-per-class 15 `
  --model-path static/models/hand_landmarker.task `
  --camera 0
```

Phím điều khiển trong cửa sổ webcam:
- `c`: chụp 1 mẫu (chỉ lưu khi phát hiện bàn tay)
- `r`: tự động chụp mỗi `0.25s` đến đủ `samples-per-class`
- `x`: dừng tự động chụp
- `n` / `p`: sang chữ tiếp theo / quay lại chữ trước
- `q`: lưu CSV và thoát
- Có thể dùng `--labels A,B,C` để chọn tập con hoặc `--append` để nối thêm vào CSV có sẵn.

### Bước 5 — Đánh giá độc lập trên tập test laptop

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py `
  --test-csv data/test/laptop_test_landmarks.csv `
  --models-dir models `
  --reports-dir reports
```

Đầu ra:
- `reports/laptop_evaluation_summary.json` (Accuracy, Macro-F1, F1 từng lớp, top 5 cặp nhầm, độ trễ ms/mẫu)
- `reports/laptop_confusion_matrix.png`
- `reports/laptop_ablation_comparison.csv`
- `reports/laptop_threshold_curve.csv`

> **Tùy chọn vòng 2 (không rò rỉ dữ liệu):** Nếu muốn hiệu chỉnh thêm cho camera laptop, hãy quay một phiên riêng ở ánh sáng/góc khác (khác `session_id` với tập test, ví dụ `laptop_calib_1`) rồi chạy lại `train.py --extra-train-csv data/processed/laptop_calib_1.csv` và đánh giá lại trên `data/test/laptop_test_landmarks.csv`.

---

## 5. Tài liệu API & Chạy kiểm thử (`pytest`)

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/health` | Trạng thái server, `model_loaded`, `model_name`, `classes`, `default_threshold`, `llm_provider` |
| `POST` | `/predict` | Nhận `{"landmarks": [[x,y,z]×21], "threshold": 0.70}` (mét) → `letter`, `uncertain`, `confidence`, `top3`, `latency_ms` (422 nếu sai kích thước hoặc NaN/Inf) |
| `POST` | `/predict-image` | Upload ảnh (`multipart/form-data`, trường `file`, query `threshold`) → `hand_detected` + kết quả dự đoán (400 nếu ảnh hỏng) |
| `POST` | `/format-text` | Nhận `{"raw_text": "..."}` → khôi phục dấu tiếng Việt qua Gemini/Groq (timeout 8s, tự fallback an toàn) |
| `GET` | `/` & `/docs` | Giao diện web demo và OpenAPI/Swagger UI |

Chạy toàn bộ unit test (bắt buộc sạch warning):

```powershell
.\.venv\Scripts\python.exe -m pytest -v -W error
```

---

## 6. Triển khai miễn phí lên Hugging Face Spaces (Docker)

1. Đảm bảo đã huấn luyện xong và commit `models/vsl_model.joblib`, `models/labels.json` (không commit `.venv/`, `.env`, `data/raw/`, `data/processed/`, `data/test/`, `static/models/*.task`, `static/vendor/` — đã được loại trừ trong `.gitignore`).
2. `Dockerfile` dùng `python:3.14-slim`, cài thư viện hệ thống tối thiểu cho OpenCV, cài `requirements.txt`, tự chạy `python scripts/setup_assets.py` lúc build, tạo user không quyền root (`UID 1000`) và mở cổng `7860`. `.dockerignore` loại bỏ `.venv`, `.git`, `data`, `tests`, `docs`, `reports`, `.env`, `.superpowers` để `COPY . .` gọn nhẹ và không lỗi ngay cả khi chưa có thư mục `models/`.
3. Tạo Space mới trên Hugging Face:
   - SDK: **Docker** (Blank)
   - Hardware: **CPU basic (Free)**
4. Đẩy repository lên HF Spaces remote (hoặc liên kết GitHub Actions).
5. Vào **Settings → Variables and secrets → New secret** trên Space và thêm một trong hai biến (tùy chọn):
   - `GEMINI_API_KEY` (mặc định dùng `gemini-2.5-flash`, đổi bằng `GEMINI_MODEL`)
   - `GROQ_API_KEY` (mặc định dùng `llama-3.1-8b-instant`, đổi bằng `GROQ_MODEL`)
6. Space tự build Docker image và cấp HTTPS miễn phí (bắt buộc để trình duyệt cho phép truy cập webcam).

Kiểm tra nhanh image Docker tại máy nếu có Docker Desktop:

```powershell
docker build -t vsl-sign-reader .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY="" vsl-sign-reader
```

---

## 7. Giới hạn & Lưu ý đạo đức / bảo mật

- **Phạm vi mô hình:** Chỉ nhận diện **bảng chữ cái tĩnh cơ bản** của VSL (1 bàn tay). Chưa hỗ trợ ký hiệu động theo chuỗi video (LSTM/GRU), biểu cảm khuôn mặt hay câu 2 tay. Dấu thanh/dấu mũ tiếng Việt được khôi phục ở tầng LLM dựa trên ngữ cảnh nên đôi khi có thể chọn sai tên riêng hoặc từ viết tắt hiếm.
- **Quyền riêng tư:** Ở chế độ webcam trực tiếp trên trình duyệt, khung hình video được xử lý ngay trên máy người dùng — chỉ có 21×3 tọa độ khung xương được gửi tới `/predict`. Ứng dụng không đăng nhập người dùng, không lưu trữ video hay cơ sở dữ liệu.
- **Bảo mật API key:** Tuyệt đối không commit file `.env` hoặc nhúng `GEMINI_API_KEY` / `GROQ_API_KEY` vào mã nguồn frontend.
