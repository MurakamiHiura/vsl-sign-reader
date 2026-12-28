# VSL Live Fingerspelling Reader

Đồ án cá nhân môn Trí tuệ nhân tạo với Python. Ứng dụng dùng webcam laptop để đọc 39 ký hiệu tĩnh trong Ngôn ngữ Ký hiệu Việt Nam (29 chữ cái tiếng Việt gồm `Ă, Â, Đ, Ê, Ô, Ơ, Ư` và 10 chữ số `0–9`), ghép dần thành chữ trên màn hình rồi tùy chọn gọi Gemini hoặc Groq thêm dấu tiếng Việt.

## Cách hoạt động

Khi một người đánh vần tên riêng, địa chỉ hay số điện thoại bằng thủ ngữ, người không rành VSL thường phải tra bảng ảnh từng chữ. Ứng dụng này đọc trực tiếp từ webcam để rút ngắn bước đó.

Luồng xử lý đi qua bốn bước:

1. Trình duyệt mở webcam và chạy MediaPipe HandLandmarker cục bộ (~30 FPS). Tọa độ 2D dùng để vẽ khung xương bàn tay lên canvas, còn 21 điểm 3D theo đơn vị mét (`hand_world_landmarks`) gửi lên API mỗi 150 ms.
2. Backend FastAPI (cổng `7860`) trừ tọa độ cổ tay, chia cho khoảng cách L2 lớn nhất để thành vector 63 số, rồi đưa vào mô hình MLP đã train (`models/vsl_model.joblib`, nặng 240 KB).
3. Nếu xác suất dự đoán thấp hơn ngưỡng mặc định (`0.90`), giao diện báo "Không chắc chắn". Nếu vượt ngưỡng và người dùng giữ yên dáng tay 800 ms, chữ đó mới được ghi vào ô văn bản để tránh lặp `AAAA`.
4. Bấm nút Format sẽ gọi `/format-text` (Gemini hoặc Groq, timeout 8 giây) để thêm dấu tiếng Việt. Nếu mất mạng hoặc chưa cài API key, API trả lại nguyên chuỗi thô với `provider: "fallback"`.

Các file `.task` và WASM của MediaPipe được tải sẵn về máy bằng `scripts/setup_assets.py`, nên bản chạy ở `http://localhost:7860` vẫn dùng được khi không có Wi-Fi.

## Dữ liệu và kết quả train

Tập huấn luyện ghép từ hai nguồn công khai:

- QIPEDC (Bộ GD&ĐT, tải trên Kaggle): 58 video HD của đủ 29 chữ cái tiếng Việt và 10 chữ số `0–9`, gồm cả biến thể Bắc/Nam/Trung. Trích 20 khung hình ở đoạn giữa mỗi video (`30%–70%`) thu được 1.031 mẫu (MediaPipe bắt được tay ở 88,9% khung hình).
- Viet Nam Sign Language Detection v6 (ĐH Bách Khoa TP.HCM, trên Roboflow Universe): 22 chữ cái gốc. Sau khi lọc trùng theo ảnh gốc (`--dedupe-source-id`) thu thêm 2.173 mẫu, nâng tổng tập train lên 3.204 mẫu cho 39 lớp.

Trên bộ Roboflow v6, MediaPipe chỉ bắt được tay ở 27% ảnh (thấp nhất ở `X` 0,5%, `O` 1,1%, `I` 1,5%, `Q` 4,8% và `M` 5,5%) vì ảnh có các ô vuông đen cutout che ngón tay và khung cắt khá sát. Gộp chung với QIPEDC giúp không lớp nào bị thiếu mẫu.

Đánh giá bằng kiểm định chéo 5-fold theo nhóm (`StratifiedGroupKFold` gom theo `source_id`, đã bỏ hậu tố `.rf.<hash>` của Roboflow):

| Mô hình | Accuracy | Macro-F1 |
|---|---:|---:|
| MLP (`normalized_augmented`) | 91,82% | 86,30% |
| KNN | 90,98% | 85,32% |
| RandomForest | 90,76% | 84,63% |
| SVM (RBF + Calibrated) | 77,12% | 53,06% |

So với chỉ train riêng trên QIPEDC (82,15% accuracy, 80,60% macro-F1), gộp thêm Roboflow v6 tăng 9,67 điểm accuracy và 5,70 điểm macro-F1. Ở ngưỡng `0.90` (chọn từ xác suất out-of-fold CV), độ chính xác trên các mẫu được chấp nhận đạt 97,89% và 12,8% mẫu rơi vào trạng thái không chắc chắn. Các bảng chi tiết lưu trong `reports/` (`cv_model_comparison.csv`, `cv_ablation.csv`, `cv_threshold_curve.csv`, `pose_reference.png`).

## Cài đặt và chạy trên Windows

Yêu cầu Python 3.14 (64-bit) và Git. Các gói ảnh hưởng tới file `.joblib` (`mediapipe==1.5.0`, `scikit-learn==1.10.0`, `numpy==2.5.5`, `joblib==1.6.0`) đã khóa phiên bản trong `requirements.txt`.

```powershell
git clone https://github.com/MurakamiHiura/vsl-sign-reader.git
cd vsl-sign-reader

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt

python scripts/setup_assets.py
```

Chạy server cục bộ:

```powershell
# Chạy không cần API key LLM (fallback giữ nguyên văn bản thô)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860

# Hoặc nạp file .env sau khi điền GEMINI_API_KEY / GROQ_API_KEY từ .env.example
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --env-file .env --host 0.0.0.0 --port 7860

# Hoặc truyền biến môi trường trực tiếp trong PowerShell
$env:GEMINI_API_KEY = "your-api-key"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Mở `http://localhost:7860` để dùng giao diện webcam và `http://localhost:7860/docs` để xem Swagger UI. Nếu chưa có `models/vsl_model.joblib`, server vẫn chạy được để kiểm tra `/health` (`model_loaded: false`), còn `/predict` trả mã `503`.

## Train lại và chấm điểm trên laptop

### Train lại từ dữ liệu thô

Giải nén bộ Kaggle QIPEDC vào `data/raw/archive/` và bộ Roboflow YOLOv8 vào `data/raw/roboflow_vsl/`, sau đó chạy theo thứ tự:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_qipedc.py --archive-dir data/raw/archive --out-dir data/raw/qipedc_vsl --region all --frames-per-video 20
.\.venv\Scripts\python.exe scripts/audit_dataset.py --raw-dir data/raw/qipedc_vsl --out-grid reports/pose_reference.png
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --raw-dir data/raw/qipedc_vsl --out-csv data/processed/train_landmarks.csv --model-path static/models/hand_landmarker.task
.\.venv\Scripts\python.exe scripts/extract_landmarks.py --raw-dir data/raw/roboflow_vsl --out-csv data/processed/roboflow_landmarks.csv --model-path static/models/hand_landmarker.task --dedupe-source-id
.\.venv\Scripts\python.exe scripts/train.py --train-csv data/processed/roboflow_landmarks.csv --extra-train-csv data/processed/train_landmarks.csv --models-dir models --reports-dir reports
```

### Quay tập test riêng trên camera trước laptop

Mở `reports/pose_reference.png` để đối chiếu dáng tay, rồi quay tập test độc lập bằng camera trước laptop:

```powershell
.\.venv\Scripts\python.exe scripts/collect_landmarks.py `
  --labels-json models/labels.json `
  --output data/test/laptop_test_landmarks.csv `
  --session-id laptop_eval_1 `
  --samples-per-class 15 `
  --model-path static/models/hand_landmarker.task `
  --camera 0
```

Trong cửa sổ webcam: `c` chụp 1 mẫu, `r` chụp tự động mỗi `0.25s`, `x` dừng chụp tự động, `n` sang chữ sau, `p` về chữ trước, `q` lưu CSV và thoát. Dùng `--labels A,B,C` nếu chỉ muốn quay thử một nhóm chữ, hoặc `--append` để nối tiếp phiên trước.

Chạy đánh giá trên tập vừa quay:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py `
  --test-csv data/test/laptop_test_landmarks.csv `
  --models-dir models `
  --reports-dir reports
```

Kết quả xuất vào `reports/`: `laptop_evaluation_summary.json`, `laptop_confusion_matrix.png`, `laptop_ablation_comparison.csv` và `laptop_threshold_curve.csv`.

## API và kiểm thử

| Endpoint | Mô tả |
|---|---|
| `GET /health` | Trạng thái server, tên model, danh sách 39 lớp, `default_threshold`, `llm_provider` |
| `POST /predict` | Nhận `{"landmarks": [[x,y,z]×21], "threshold": 0.90}`, trả về `letter`, `uncertain`, `confidence`, `top3`, `latency_ms` (`422` nếu sai kích thước hoặc `NaN`/`Inf`) |
| `POST /predict-image` | Upload ảnh (`file`, tối đa 10 MB, query `?threshold=...`), trả thêm `hand_detected` (`400` nếu ảnh hỏng, `413` nếu quá 10 MB) |
| `POST /format-text` | Nhận `{"raw_text": "..."}`, gọi Gemini hoặc Groq thêm dấu tiếng Việt (timeout 8 giây, lỗi thì trả lại chữ gốc với `provider: "fallback"`) |
| `GET /`, `GET /docs` | Giao diện web và Swagger UI |

Chạy bộ 113 unit/API test:

```powershell
.\.venv\Scripts\python.exe -m pytest -v -W error
```

## Deploy miễn phí lên Render (Docker)

`Dockerfile` dùng `python:3.14-slim`, tự chạy `scripts/setup_assets.py` lúc build, chạy dưới user `UID 1000` và tự lắng nghe theo biến môi trường `PORT` (mặc định `7860`).

1. Đăng nhập https://render.com bằng tài khoản GitHub (gói Free không cần thẻ tín dụng).
2. Chọn New -> Web Service, kết nối repo `MurakamiHiura/vsl-sign-reader` (nhánh `main`).
3. Chọn Language là Docker, Instance Type là Free (512 MB RAM).
4. Ở mục Environment Variables, thêm `GEMINI_API_KEY` (hoặc `GROQ_API_KEY`) nếu muốn bật thêm dấu tiếng Việt online, rồi bấm Deploy Web Service.

Render cấp sẵn HTTPS cho webcam. Gói Free sẽ ngủ sau 15 phút không có truy cập và mất khoảng 30–50 giây để khởi động lại ở lần mở đầu tiên.

Kiểm tra Docker ở máy trước khi đẩy:

```powershell
docker build -t vsl-sign-reader .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY="" vsl-sign-reader
```

## Giới hạn

Model chỉ nhận ký hiệu tĩnh bằng một tay (29 chữ cái tiếng Việt và 10 chữ số `0–9`), chưa nhận câu ký hiệu chuyển động hay biểu cảm khuôn mặt. Khi LLM thêm dấu cho chuỗi chữ đánh vần, tên riêng lạ hoặc từ viết tắt có thể bị đoán sai và cần sửa lại bằng tay.

Ở chế độ webcam trên trình duyệt, khung hình được MediaPipe xử lý ngay trên máy người dùng và chỉ gửi 21 tọa độ bàn tay về `/predict`. Ứng dụng không lưu ảnh hay video webcam. File `.env` đã được đưa vào `.gitignore` để tránh lọt API key lên Git.
