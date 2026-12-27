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

Ứng dụng đọc **chữ cái và chữ số Ngôn ngữ Ký hiệu Việt Nam (VSL)** trực tiếp qua camera trước của laptop. Chương trình nhận 39 ký hiệu tĩnh (29 chữ cái tiếng Việt gồm cả `Ă, Â, Đ, Ê, Ô, Ơ, Ư` và 10 chữ số `0–9`), ghép dần thành từ/chuỗi trên màn hình, rồi tùy chọn gọi Gemini hoặc Groq để thêm dấu tiếng Việt cho dễ đọc.

Đồ án cá nhân môn *Trí tuệ nhân tạo với Python*.

## Bài toán & hướng làm

Người mới học VSL hoặc nhân viên tiếp tân, sinh viên bình thường khi cần đọc tên riêng, địa chỉ hay mã số được đánh vần bằng thủ ngữ thường phải tra bảng ảnh tĩnh hoặc nhờ ký hiệu lại nhiều lần. Việc viết luật `if-else` theo góc ngón tay không chịu nổi khi đổi người, đổi khoảng cách hay nghiêng cổ tay.

Thay vì train trực tiếp trên ảnh pixel (dễ học nhầm phông nền phòng và chạy chậm trên CPU laptop), dự án dùng **MediaPipe HandLandmarker** lấy 21 điểm mốc 3D theo đơn vị mét (`hand_world_landmarks`), chuẩn hóa về gốc cổ tay rồi phân loại bằng `scikit-learn`. Cách này giúp:

- File model sau khi train (`models/vsl_model.joblib`) chỉ nặng khoảng **240 KB**, chạy nhẹ trên CPU laptop và deploy miễn phí trên Hugging Face Spaces không bị thiếu RAM.
- Tách riêng backend **FastAPI** (cổng `7860`) với trang HTML/JS gọn nhẹ. Trình duyệt tự chạy MediaPipe để vẽ khung xương tay (~30 FPS) và chỉ gửi 63 con số JSON lên `/predict`, nên gần như không bị trễ mạng.
- Chạy được cả lúc mất Wi-Fi ở lớp: `scripts/setup_assets.py` tải sẵn file `.task` và bộ JS/WASM về máy trước.

```text
Webcam laptop (~30 FPS) / Ảnh tải lên
  -> MediaPipe HandLandmarker (2D để vẽ khung xương, 3D world landmarks để dự đoán)
  -> Chuẩn hóa theo cổ tay & độ lớn bàn tay (vector 63 số)
  -> FastAPI /predict (MLP model, ngưỡng tin cậy mặc định 0.90)
  -> Hold-to-Commit (giữ ổn định 0.8s mới chốt 1 ký tự, tránh lặp "AAAA")
  -> Tùy chọn gọi /format-text (Gemini / Groq) thêm dấu tiếng Việt, lỗi thì giữ nguyên chữ thô
```

## Kết quả huấn luyện hiện tại

Dữ liệu train gộp từ hai nguồn công khai:
1. **QIPEDC (Bộ GD&ĐT — tải từ Kaggle):** 58 video HD của đủ 29 chữ cái tiếng Việt và 10 chữ số `0–9` (gồm cả biến thể Bắc/Nam/Trung), trích khung hình ở đoạn giữa video (`30%–70%`) được **1.031 mẫu** (tỷ lệ MediaPipe bắt tay đạt **88,9%**).
2. **Viet Nam Sign Language Detection v6 (ĐH Bách Khoa TP.HCM — Roboflow Universe):** lọc trùng theo ảnh gốc (`--dedupe-source-id`) được thêm **2.173 mẫu** cho 22 chữ cái gốc, tổng cộng **3.204 mẫu** trên 39 lớp.

*(Lưu ý nhỏ: bộ Roboflow v6 có nhiều ô vuông đen cutout che ngón tay nên tỷ lệ MediaPipe bắt tay chỉ đạt 27%, đặc biệt thấp ở các chữ khép tay như `X, O, I, Q, M`. Nhờ gộp với bộ QIPEDC, tất cả 39 lớp đều giữ đủ mẫu sạch.)*

Kết quả kiểm định chéo 5-fold theo nhóm (`StratifiedGroupKFold` theo `source_id`, đã cắt hậu tố `.rf.<hash>` của Roboflow để không rò rỉ dữ liệu):

| Mô hình | Accuracy | Macro-F1 |
|---|---:|---:|
| **MLP (`normalized_augmented`)** | **91,82%** | **86,30%** |
| KNN | 90,98% | 85,32% |
| RandomForest | 90,76% | 84,63% |
| SVM (RBF + Calibrated) | 77,12% | 53,06% |

- So với chỉ dùng riêng QIPEDC (82,15% accuracy / 80,60% macro-F1), việc gộp thêm Roboflow v6 tăng **+9,67% accuracy** và **+5,70% macro-F1**.
- Khi đặt ngưỡng tin cậy mặc định **`0.90`** (tự chọn từ xác suất out-of-fold CV), độ chính xác trên các dự đoán được chấp nhận đạt **97,89%** (12,8% khung hình mơ hồ được báo `"Không chắc chắn"` thay vì đoán bừa).
- Chi tiết từng bảng số liệu nằm trong thư mục `reports/` (`cv_model_comparison.csv`, `cv_ablation.csv`, `cv_threshold_curve.csv`, `pose_reference.png`).

## Cài đặt & chạy trên Windows (PowerShell)

Cần **Python 3.14 (64-bit)** và Git. Phiên bản các thư viện chính (`mediapipe==1.5.0`, `scikit-learn==1.10.0`, `numpy==2.5.5`, `joblib==1.6.0`) đã khóa trong `requirements.txt` để model train trên máy bàn mở được ngay trên laptop và Docker.

```powershell
git clone https://github.com/MurakamiHiura/vsl-sign-reader.git
cd vsl-sign-reader

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

# Tải hand_landmarker.task và bộ JS/WASM về local để chạy offline
python scripts/setup_assets.py
```

Chạy server cục bộ (có 3 cách tùy bạn có gắn API key LLM hay không):

```powershell
# 1. Chạy thuần offline / fallback (không cần API key)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860

# 2. Chạy kèm file .env (tạo từ .env.example rồi điền GEMINI_API_KEY hoặc GROQ_API_KEY)
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --env-file .env --host 0.0.0.0 --port 7860

# 3. Hoặc gán nhanh biến môi trường trong cửa sổ PowerShell hiện tại
$env:GEMINI_API_KEY = "your-api-key"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Mở trình duyệt tại `http://localhost:7860` (và Swagger API tại `http://localhost:7860/docs`).

Nếu chưa có file `models/vsl_model.joblib`, server vẫn khởi động bình thường để xem `/health` (`model_loaded: false`) và `/docs`, còn `/predict` sẽ báo `503`.

## Quy trình chuẩn bị dữ liệu, train lại & chấm điểm trên laptop

### 1. Chuẩn bị dữ liệu & train lại (trên máy bàn)

Giải nén bộ Kaggle QIPEDC vào `data/raw/archive/` và bộ Roboflow YOLOv8 vào `data/raw/roboflow_vsl/`, rồi chạy:

```powershell
# Trích khung hình tĩnh từ 58 video QIPEDC (39 lớp, đủ 3 miền)
.\.venv\Scripts\python.exe scripts/prepare_qipedc.py --archive-dir data/raw/archive --out-dir data/raw/qipedc_vsl --region all --frames-per-video 20

# Kiểm tra phân bố lớp và tạo ảnh bảng mẫu dáng tay reports/pose_reference.png
.\.venv\Scripts\python.exe scripts/audit_dataset.py --raw-dir data/raw/qipedc_vsl --out-grid reports/pose_reference.png

# Trích xuất 21x3 hand_world_landmarks cho cả hai bộ
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --raw-dir data/raw/qipedc_vsl --out-csv data/processed/train_landmarks.csv --model-path static/models/hand_landmarker.task
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --raw-dir data/raw/roboflow_vsl --out-csv data/processed/roboflow_landmarks.csv --model-path static/models/hand_landmarker.task --dedupe-source-id

# Train gộp, so sánh 4 thuật toán, chạy ablation và xuất model
.\.venv\Scripts\python.exe scripts/train.py --train-csv data/processed/roboflow_landmarks.csv --extra-train-csv data/processed/train_landmarks.csv --models-dir models --reports-dir reports
```

### 2. Quay tập kiểm thử riêng trên camera trước laptop & đánh giá

Để đo trung thực độ chính xác thực tế (không dùng dữ liệu đã từng train), mở `reports/pose_reference.png` xem chuẩn dáng tay rồi quay tập test riêng trên laptop:

```powershell
.\.venv\Scripts\python.exe scripts/collect_landmarks.py `
  --labels-json models/labels.json `
  --output data/test/laptop_test_landmarks.csv `
  --session-id laptop_eval_1 `
  --samples-per-class 15 `
  --model-path static/models/hand_landmarker.task `
  --camera 0
```

Phím điều khiển trong cửa sổ OpenCV: `c` chụp 1 mẫu, `r` tự động chụp mỗi `0.25s`, `x` dừng chụp tự động, `n`/`p` đổi chữ kế tiếp/trước đó, `q` lưu và thoát. Có thể thêm `--labels A,B,C` để quay thử một nhóm chữ trước hoặc `--append` để quay tiếp phiên trước.

Sau đó chạy script đánh giá độc lập:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py `
  --test-csv data/test/laptop_test_landmarks.csv `
  --models-dir models `
  --reports-dir reports
```

Script tạo 4 file trong `reports/`: `laptop_evaluation_summary.json` (Accuracy, Macro-F1, F1 từng lớp, top 5 cặp nhầm nhiều nhất, độ trễ suy luận ms), `laptop_confusion_matrix.png`, `laptop_ablation_comparison.csv` và `laptop_threshold_curve.csv`.

## API & kiểm thử tự động (`pytest`)

| Endpoint | Mục đích |
|---|---|
| `GET /health` | Trả về trạng thái server, tên model, danh sách 39 lớp, `default_threshold`, và `llm_provider` (`gemini` / `groq` / `fallback`) |
| `POST /predict` | Nhận `{"landmarks": [[x,y,z]×21], "threshold": 0.90}` → trả `letter`, `uncertain`, `confidence`, `top3`, `latency_ms` (`422` nếu sai định dạng hoặc `NaN`/`Inf`) |
| `POST /predict-image` | Upload file ảnh (`file`, giới hạn 10 MB, query `?threshold=...`) → trả thêm `hand_detected` (`400` nếu ảnh hỏng, `413` nếu quá dung lượng) |
| `POST /format-text` | Nhận `{"raw_text": "..."}` → gọi Gemini/Groq thêm dấu tiếng Việt (timeout 8s, lỗi thì trả nguyên chuỗi gốc kèm `provider: "fallback"`) |
| `GET /` & `GET /docs` | Giao diện web và tài liệu Swagger UI |

Chạy toàn bộ 113 unit/API test:

```powershell
.\.venv\Scripts\python.exe -m pytest -v -W error
```

## Deploy miễn phí lên Hugging Face Spaces (Docker)

Repo đã có sẵn `Dockerfile` (`python:3.14-slim`, tự chạy `scripts/setup_assets.py` lúc build, user `UID 1000`, mở cổng `7860`) và YAML cấu hình Space ở đầu file này.

1. Tạo Space mới tại https://huggingface.co/new-space → chọn **SDK = Docker (Blank)**, **CPU basic (Free)**, **Public**.
2. Đẩy nhánh `main` từ máy lên Space:
   ```powershell
   git remote add hf https://huggingface.co/spaces/<hf-username>/vsl-sign-reader
   git push hf main
   ```
3. Vào **Settings → Variables and secrets** của Space, thêm `GEMINI_API_KEY` (hoặc `GROQ_API_KEY`) nếu muốn bật khôi phục dấu tiếng Việt online. Hugging Face tự cấp HTTPS để trình duyệt mở được webcam.

Nếu có Docker Desktop ở máy, có thể test build trước:

```powershell
docker build -t vsl-sign-reader .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY="" vsl-sign-reader
```

## Giới hạn & quyền riêng tư

- **Phạm vi nhận diện:** Chỉ đọc ký hiệu tĩnh 1 tay (29 chữ cái tiếng Việt + 10 chữ số `0–9`), chưa đọc câu ký hiệu động nhiều khung hình bằng hai tay hay biểu cảm khuôn mặt. Khi ghép nhiều ký tự và thêm dấu bằng LLM, tên riêng hiếm hoặc từ viết tắt đôi lúc vẫn cần chỉnh tay.
- **Quyền riêng tư:** Video webcam được MediaPipe xử lý trực tiếp trên trình duyệt; chỉ tọa độ 21 điểm bàn tay gửi về API. Ứng dụng không lưu hình ảnh, không lưu video và không dùng cơ sở dữ liệu người dùng.
- **Bảo mật key:** File `.env` đã nằm trong `.gitignore`; không đưa `GEMINI_API_KEY` hay `GROQ_API_KEY` vào mã nguồn frontend hoặc commit lên Git.
