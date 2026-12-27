# Đặc Tả Thiết Kế — Hệ Thống Đọc Ngôn Ngữ Ký Hiệu Việt Nam (VSL Live Fingerspelling Reader)

**Ngày tạo:** 27/12/2026  
**Tác giả:** Làm cá nhân 1 người (*Môn Trí tuệ nhân tạo với Python* — Đồ án cuối kỳ 60%, hướng `"Tự đề xuất"`)  
**Hạn chót (Deadline):** Thứ Tư, 30/12/2026 (chạy nước rút ~2,5 ngày)  
**Thư mục dự án:** `c:\Users\Hiura\Downloads\AIPython\vsl-sign-reader` (không dấu, không khoảng trắng)

---

## 1. Mục đích & Lý do làm đề tài

Xây dựng hệ thống **đọc chữ cái Ngôn ngữ Ký hiệu Việt Nam (VSL) theo thời gian thực** qua camera trước của laptop, chạy mượt 100% cục bộ khi thuyết trình và triển khai online miễn phí để đáp ứng đầy đủ mọi tiêu chí chấm điểm của môn học ([danh-muc-de-tai-do-an.md](file:///c:/Users/Hiura/Downloads/AIPython/AIPython/danh-muc-de-tai-do-an.md)).

- **Người dùng cụ thể (Câu 1 Phiếu đăng ký):** Sinh viên, người mới học VSL hoặc nhân viên tiếp tân/dịch vụ (người nghe) cần đọc tên riêng, địa chỉ hoặc từ ngắn được đánh vần bằng thủ ngữ VSL thông qua webcam laptop.
- **Vì sao cần AI (Câu 3 Phiếu đăng ký):** Hình dáng bàn tay thay đổi liên tục theo kích thước tay từng người, góc camera, độ cong ngón tay và điều kiện ánh sáng — không thể viết bằng các lệnh `if-else` cố định. Mô hình học máy trên tọa độ khung xương bàn tay chuẩn hóa giúp nhận diện ổn định hơn nhiều.
- **Chiến lược ăn điểm Rubric:**
  - Đạt đủ **6 yêu cầu kỹ thuật tối thiểu** (tránh trần điểm 6,0/10): có AI thật, có FastAPI tách riêng, có giao diện dùng được, có bộ test + chỉ số đánh giá bằng số, có GitHub + README chạy lại được, đã triển khai truy cập được từ ngoài.
  - Đủ điều kiện nhận **+0,3 điểm cộng** (kết hợp CV + LLM khôi phục dấu tiếng Việt) và **+0,2 điểm cộng** (đóng gói Docker và triển khai sạch trên Hugging Face Spaces).

---

## 2. Mục tiêu, Phạm vi không làm & Những lỗi cần tránh

### Mục tiêu (Goals)
- Nhận diện **bảng chữ cái tĩnh cơ bản của VSL** (~22–24 lớp khớp với bộ dữ liệu VSL công khai đã kiểm tra) theo thời gian thực (~30 FPS trên trình duyệt, độ trễ thấp).
- Ghép các chữ cái ổn định thành từ/cụm từ nhờ thanh giữ ổn định (**hold-to-commit**) và các nút/phím tắt đơn giản.
- Tùy chọn dùng LLM miễn phí (`Gemini` hoặc `Groq`) để **khôi phục dấu tiếng Việt và sửa lỗi đánh vần nhẹ** (VD: `XIN CHAO TOI TEN MINH` → `"Xin chào, tôi tên Minh"`), có cơ chế dự phòng an toàn khi mất mạng hoặc không có API key.
- Hỗ trợ quy trình **train trên máy bàn (desktop) → chép sang laptop chạy demo → deploy lên cloud** bằng file model gọn nhẹ (`vsl_model.joblib`).
- Có bộ đánh giá số liệu nghiêm túc, không rò rỉ dữ liệu cho mục C của rubric: so sánh 4 thuật toán ML, thí nghiệm trước/sau (ablation), ma trận nhầm lẫn (confusion matrix), phân tích các cặp chữ hay nhầm nhất, chọn ngưỡng tin cậy có căn cứ và đo độ trễ suy luận.

### Không làm (Non-Goals)
- Ký hiệu động (cả từ/câu chuyển động theo chuỗi video bằng LSTM/GRU, biểu cảm khuôn mặt hay ngữ pháp 2 tay).
- Nhận diện dấu thanh/dấu mũ chuyển động trực tiếp trong mô hình thị giác (phần này giao cho tầng LLM khôi phục dấu xử lý gọn).
- Các framework frontend nặng (React/Vite/Webpack/Node).
- Đăng nhập người dùng, lưu cơ sở dữ liệu hay lưu video webcam lên server.

### Những lỗi tuyệt đối tránh (Anti-Goals)
- **Rò rỉ dữ liệu (Data leakage):** Không bao giờ chia các khung hình gần giống nhau vào cả tập train và tập test; đánh giá trung thực trên tập test quay riêng từ camera trước laptop.
- **Đoán bừa khi không chắc:** Không ép hiển thị kết quả khi độ tin cậy thấp; phải hiện `"Không chắc chắn"` khi nhỏ hơn ngưỡng.
- **Lặp chữ liên tục (`AAAA`):** Không nối chữ mỗi khung hình; bắt buộc có cơ chế giữ tay ổn định + chống lặp.
- **Lỗi khi thuyết trình:** Không bao giờ để hệ thống sập nếu mất mạng, hết hạn mức LLM hay thiếu API key — luôn tự động trả về chuỗi văn bản thô.

---

## 3. Ràng buộc kỹ thuật

- **Nhân sự & Thời gian:** 1 người làm trong **~2,5 ngày** (tối CN 27/12 → Thứ Tư 30/12).
- **Môi trường Python:** Windows 64-bit, `Python 3.14`; khóa cứng phiên bản thư viện trong `requirements.txt` (`mediapipe==1.5.0`, `scikit-learn==1.10.0`, `fastapi`, `uvicorn`, `opencv-python`, `numpy`, `joblib`, `httpx`, `pydantic`, `pytest`) đồng nhất giữa máy bàn, laptop và Docker (`python:3.14-slim`) để load file `.joblib` không bị lệch phiên bản.
- **API MediaPipe:** Dùng API mới `mediapipe.tasks.python.vision.HandLandmarker` (file `.task`), KHÔNG dùng `mp.solutions.hands` đã bị bỏ.
- **Triển khai (Deployment):** **Hugging Face Spaces (Docker)** miễn phí (2 vCPU, 16 GB RAM, cổng `7860`, có sẵn HTTPS để trình duyệt mở được webcam). Đồng thời chạy được **100% cục bộ** tại `http://localhost:7860` khi bảo vệ đồ án.
- **Đạo đức & Bảo mật:** Đưa dữ liệu thô, `.venv/`, `.env` chứa API key và file model nặng `.task` vào `.gitignore`.

---

## 4. Các hướng tiếp cận đã cân nhắc & Lựa chọn

| Hướng tiếp cận | Đánh đổi | Quyết định |
|---|---|---|
| **A. MediaPipe Hand Landmarker (21 điểm mốc 3D) + Bộ phân loại `scikit-learn`/MLP chuẩn hóa theo cổ tay + LLM khôi phục dấu tiếng Việt** | Train dưới 60 giây trên CPU máy bàn; chạy ~30 FPS trên laptop; không bị ảnh hưởng bởi phông nền/ánh sáng phòng; file model <5 MB dễ deploy miễn phí lên HF Spaces; nối tiếp trực tiếp Buổi 4 + 5 và ăn điểm cộng CV + LLM. | **Chọn** |
| **B. Fine-tune YOLO (`yolo26n` từ Buổi 6) trên ảnh bounding box VSL** | Tái sử dụng code Buổi 6, *nhưng* train/chạy chậm hơn trên CPU laptop, dễ học nhầm nền/màu da và container PyTorch nặng khi deploy free. | Loại |
| **C. Transfer learning CNN (MobileNetV2) trên ảnh bàn tay cắt sẵn** | Cần GPU để train, vẫn nhạy cảm với nền/ánh sáng, khó giải thích hơn khung xương bàn tay. | Loại |

---

## 5. Kiến trúc hệ thống & Thiết kế chi tiết

### 5.1. Luồng dữ liệu & Trích xuất điểm mốc (`src/vsl/`)

1. **Tập dữ liệu huấn luyện công khai (`data/raw/`):**
   - Nguồn: Bộ dữ liệu bảng chữ cái VSL công khai trên Roboflow Universe (ví dụ: *Viet Nam Sign Language Detection* của ĐH Bách Khoa TP.HCM) hoặc Kaggle. Hỗ trợ cả định dạng YOLO (`images/` + `labels/` + `data.yaml`) và định dạng thư mục theo từng lớp (`<tên_chữ>/<ảnh>.jpg`).
   - Script kiểm tra (`scripts/audit_dataset.py`): kiểm tra nhãn, in số lượng ảnh từng lớp, giữ lại các chữ cái tĩnh hợp lệ (VD: `A..Y` + `Đ` nếu có), và tạo ảnh bảng mẫu `reports/pose_reference.png` (mỗi chữ 1 ảnh mẫu) để bạn đối chiếu đúng chuẩn ký hiệu của bộ dữ liệu khi tự quay tập test trên laptop.
2. **Trích xuất điểm mốc (`src/vsl/landmarks.py`, `scripts/extract_landmarks.py`):**
   - Chạy `HandLandmarker` (`RunningMode.IMAGE`, `num_hands=1`, `min_hand_detection_confidence=0.5`) trên từng ảnh train. Nếu ảnh có bounding box YOLO thì cắt vùng tay với **lề 20% và đệm thành hình vuông 1:1** trước khi đưa vào MediaPipe để nhận tay chính xác hơn.
   - **Hệ tọa độ (Quyết định kỹ thuật #1):** Dùng tọa độ 3D theo đơn vị mét **`hand_world_landmarks`** (`21×3`) thay vì tọa độ ảnh 2D `hand_landmarks`. Cách này triệt tiêu hoàn toàn hiện tượng méo tỷ lệ khung hình giữa ảnh cắt vuông khi train và webcam 16:9 trên laptop, đồng thời giúp phép xoay ảnh chính xác về mặt hình học.
   - **Chống rò rỉ dữ liệu theo `source_id` (Quyết định kỹ thuật #2):** Tự động cắt bỏ hậu tố tăng cường dữ liệu của Roboflow (dạng `*.rf.<hash>`) khi tạo `source_id` để các bản sao của cùng 1 ảnh gốc luôn nằm chung 1 fold khi kiểm định chéo (CV).
   - Xuất file `data/processed/train_landmarks.csv` gồm các cột: `label, source_id, x0, y0, z0, ..., x20, y20, z20` và ghi log tỷ lệ phát hiện được tay theo từng lớp.
3. **Chuẩn hóa đặc trưng (`normalize_landmarks(points)`):**
   - Đầu vào: `21` điểm 3D `[(x_i, y_i, z_i)]`.
   - Bước 1 (Bất biến vị trí): lấy tất cả 21 điểm trừ đi tọa độ cổ tay (`point[0]`).
   - Bước 2 (Bất biến kích thước): tính `scale = max_i sqrt(x_i^2 + y_i^2 + z_i^2)`; báo `ValueError` nếu `scale < 1e-6` hoặc có giá trị `NaN/Inf`.
   - Bước 3: chia toàn bộ tọa độ cho `scale` → trả về mảng `np.ndarray` kích thước `(63,)`, kiểu `float32`.
   - Có thêm hàm `raw_landmarks_vector(points)` (giữ nguyên tọa độ thô chưa chuẩn hóa) chỉ để chạy thí nghiệm so sánh trước/sau (ablation).
4. **Tăng cường dữ liệu điểm mốc chỉ trong tập train (`augment_landmarks`):**
   - Chỉ áp dụng **bên trong tập train của từng fold** (không bao giờ áp dụng lên validation/test):
     - **Lật ngang (`x -> -x` quanh cổ tay):** giúp mô hình nhận đúng cả tay trái/tay phải và không bị lỗi lật gương webcam.
     - **Xoay trong mặt phẳng (`±15°` quanh trục z):** chịu được góc cổ tay/camera nghiêng.
     - **Nhiễu Gaussian nhẹ (`σ = 0.015`):** chịu được rung điểm mốc giữa các khung hình webcam.
5. **Công cụ quay tập kiểm thử camera trước laptop (`scripts/collect_landmarks.py`):**
   - Dùng OpenCV + MediaPipe cục bộ (`--output`, `--session-id`, `--samples-per-class`) hiển thị chữ cái cần làm ký hiệu và thu ~15–20 khung hình `hand_world_landmarks` cho mỗi chữ từ camera trước laptop ở nhiều góc/khoảng cách, lưu vào `data/test/laptop_test_landmarks.csv`.
   - **Mặc định:** Giữ tách biệt hoàn toàn để kiểm thử thực tế (zero-shot) — tuyệt đối không dùng để train.
   - **Mở rộng tùy chọn vòng 2 (Quyết định kỹ thuật #5):** Nếu đánh giá zero-shot cho thấy có vài chữ bị lệch chuẩn vùng miền/camera, `train.py` hỗ trợ sẵn cờ `--extra-train-csv` để nạp thêm 1 phiên quay hiệu chỉnh riêng biệt (khác phòng/ánh sáng và khác `session_id` với tập test) nhằm làm bảng so sánh cải tiến trước/sau mà vẫn không rò rỉ dữ liệu.

### 5.2. Huấn luyện (`scripts/train.py`) & Đánh giá độc lập (`scripts/evaluate.py`)

Tách riêng 2 script (Quyết định kỹ thuật #3) để bạn xuất được model chạy ngay trước khi quay tập test laptop, giữ ranh giới chống rò rỉ dữ liệu tuyệt đối:

- **`scripts/train.py` (Chỉ dùng tập dữ liệu công khai + kiểm định chéo 5-fold theo nhóm):**
  - So sánh 4 mô hình `scikit-learn` (nối tiếp Buổi 4) bằng `GroupKFold(n_splits=5)` theo `source_id`:
    1. `KNeighborsClassifier(n_neighbors=5, weights="distance")`
    2. `RandomForestClassifier(n_estimators=200, random_state=42)`
    3. `SVC(kernel="rbf", C=10.0, probability=True, random_state=42)`
    4. `MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42)`
  - Chạy thí nghiệm **Ablation 3 mức** trên họ mô hình tốt nhất: (1) Tọa độ thô, (2) Chuẩn hóa cổ tay/tỷ lệ, (3) Chuẩn hóa + tăng cường dữ liệu.
  - Kiểm chứng ngưỡng tin cậy `default_threshold` (`0.70`, khảo sát qua các mức `0.50, 0.60, 0.70, 0.80, 0.90`) **chỉ trên xác suất out-of-fold của CV** → xuất `reports/cv_model_comparison.csv`, `reports/cv_ablation.csv`, `reports/cv_threshold_curve.csv`.
  - Huấn luyện mô hình tốt nhất (và 3 bản ablation) trên toàn bộ tập train công khai rồi xuất:
    - `models/vsl_model.joblib`: chứa `model`, `classes`, `feature_version` (`"world_wrist_l2_v1"`), `default_threshold`, `model_name`, `sklearn_version`, `cv_macro_f1`.
    - `models/ablation_models.joblib`: lưu cả 3 bản ablation để chấm điểm trên tập laptop.
    - `models/labels.json`: danh sách lớp và siêu dữ liệu dạng JSON dễ đọc.
- **`scripts/evaluate.py` (Chấm điểm hoàn toàn trên tập test laptop chưa từng thấy):**
  - Chạy `models/vsl_model.joblib` và `models/ablation_models.joblib` trên `data/test/laptop_test_landmarks.csv`.
  - Xuất `reports/laptop_evaluation_summary.json` (Accuracy, Macro-F1, F1 từng lớp, top 5 cặp chữ hay nhầm nhất, độ trễ suy luận trung bình tính bằng ms), `reports/laptop_confusion_matrix.png`, `reports/laptop_ablation_comparison.csv`, và `reports/laptop_threshold_curve.csv`.

### 5.3. Backend FastAPI (`app/main.py`, `app/predictor.py`, `app/llm_formatter.py`)

- Chạy trên cổng `7860` (`uvicorn app.main:app --host 0.0.0.0 --port 7860`) — khớp cả máy cá nhân lẫn Hugging Face Spaces Docker. Bật CORS đầy đủ.
- Các endpoint:
  - `GET /health` → trả về trạng thái server, tên model, số lớp, danh sách lớp, ngưỡng mặc định, và trạng thái nhà cung cấp LLM (`gemini` / `groq` / `fallback`).
  - `POST /predict` → Nhận `{"landmarks": [[x, y, z] × 21 điểm hand_world_landmarks], "threshold": 0.70 (tùy chọn)}`.
    - Sai số lượng điểm hoặc có số `NaN/Inf` → trả HTTP `422`.
    - Trả về `{"letter": str | null, "uncertain": bool, "confidence": float, "threshold": float, "top3": [...], "latency_ms": float}`. Nếu `confidence < threshold` thì `uncertain = True` và `letter = None`.
  - `POST /predict-image` → Nhận file ảnh upload (`file: UploadFile`, tùy chọn `threshold`). Giải mã ảnh bằng OpenCV, chạy Python `HandLandmarker` lấy `hand_world_landmarks[0]`, trả kết quả kèm `"hand_detected": bool`. Nếu không thấy tay thì trả HTTP `200` với `hand_detected: false`; ảnh hỏng trả HTTP `400`.
  - `POST /format-text` → Nhận `{"raw_text": str}` → trả `{"raw_text", "formatted_text", "used_llm", "provider", "note"}`.
    - Gọi Gemini (`GEMINI_API_KEY`) hoặc Groq (`GROQ_API_KEY`) qua `httpx` với timeout `8s` để khôi phục dấu tiếng Việt & sửa lỗi chính tả nhẹ mà không bịa thêm nội dung.
    - Nếu chuỗi rỗng, thiếu API key, mất mạng hoặc lỗi API → **không bao giờ lỗi 500**, tự động trả về nguyên bản `raw_text` cùng `used_llm: false, provider: "fallback"`.
  - `GET /` → Phục vụ giao diện web tối giản (`static/index.html`) trong khi tài liệu API tách biệt rõ ràng tại `/docs`.

### 5.4. Giao diện HTML/JS tối giản (`static/index.html`, `static/app.js`, `static/style.css`)

- Không cần bước build, không cần Node/React.
- **Chạy offline an toàn khi thuyết trình (Quyết định kỹ thuật #4):** Script `scripts/setup_assets.py` (và Dockerfile) tải sẵn file `hand_landmarker.task` cùng bộ JS/WASM của `@mediapipe/tasks-vision` về `static/vendor/mediapipe/` và `static/models/`. Nhờ đó `http://localhost:7860` chạy **100% không cần Internet** nếu Wi-Fi lớp bị lag (có dự phòng CDN nếu chưa tải cục bộ, và tự chuyển sang gửi ảnh tới `POST /predict-image` nếu trình duyệt lỗi WASM).
- Dùng `result.landmarks[0]` (tọa độ 2D) để vẽ khung xương bàn tay lên `<canvas>` lật gương ở ~30 FPS, và gửi **`result.worldLandmarks[0]`** (`21×3`) tới `POST /predict` mỗi `150ms` (có khóa chống chồng request nếu mạng chậm).
- **Cơ chế giữ để chốt chữ (Hold-to-Commit):**
  - Mặc định: giữ ổn định `800ms`, ngưỡng tin cậy `0.70` (có thanh trượt điều chỉnh nhanh), hạ tay `400ms` hoặc chờ hồi `1200ms` để chống lặp chữ `AAAA`.
  - Khi độ tin cậy thấp hoặc không thấy tay → đặt lại thanh tiến trình và báo `"Không chắc chắn"` / `"Không thấy bàn tay"`.
- **Nút bấm & Phím tắt:** `Space` (dấu cách), `Backspace` (xóa 1 ký tự), `Clear` (xóa hết), `Format Vietnamese` (gọi `/format-text`), `Speak` (đọc tiếng Việt bằng `speechSynthesis` của trình duyệt), kèm khung nhỏ **Thử bằng ảnh tải lên** gọi `POST /predict-image` (dùng kiểm thử ngay cả khi không có webcam).

---

## 6. Kiểm thử, Triển khai & Lịch chạy nước rút 2,5 ngày

### Kiểm thử tự động (`tests/` với `pytest`)
- Kiểm tra tính bất biến của `normalize_landmarks` (dịch chuyển, co giãn, lật gương, từ chối dữ liệu rỗng/`NaN`).
- Kiểm tra hàm tăng cường dữ liệu không làm thay đổi dữ liệu gốc.
- Kiểm tra wrapper dự đoán (ngưỡng tin cậy, trạng thái `uncertain`, sắp xếp `top3`).
- Kiểm tra toàn bộ FastAPI bằng `TestClient`: `/health`, `/predict` (hợp lệ, thấp hơn ngưỡng, lỗi `422`), `/predict-image` (ảnh hỏng `400`, không thấy tay, có tay), `/format-text` (fallback khi thiếu key, giả lập gọi LLM thành công, giả lập timeout).

### Đóng gói & Triển khai (`Dockerfile`, `README.md`)
- 1 file `Dockerfile` gọn nhẹ (`python:3.14-slim`, cổng `7860`, cài thư viện + tài nguyên MediaPipe, chạy `uvicorn`).
- `README.md` đầy đủ hướng dẫn cài đặt Windows (`venv`, `pip install -r requirements.txt`, chạy server, chạy `pytest`) + cấu hình triển khai lên Hugging Face Spaces.

### Lịch chạy nước rút (Tối CN 27/12 → Thứ Tư 30/12)
- **Chặng 1 (Sáng Thứ Hai):** Dựng khung dự án, tải & kiểm tra bộ dữ liệu VSL công khai (tạo `pose_reference.png`), trích xuất điểm mốc 3D ra CSV.
- **Chặng 2 (Chiều Thứ Hai):** Chuẩn hóa + tăng cường dữ liệu, train & so sánh 4 thuật toán ML + ablation, xuất `models/vsl_model.joblib`.
- **Chặng 3 (Tối Thứ Hai / Sáng Thứ Ba):** Xây dựng FastAPI backend (`/health`, `/predict`, `/predict-image`, `/format-text`) + viết toàn bộ bộ test `pytest`.
- **Chặng 4 (Chiều Thứ Ba):** Làm giao diện HTML/JS webcam trực tiếp + thanh giữ chữ, tự quay tập test camera trước laptop, chạy `scripts/evaluate.py` xuất biểu đồ & số liệu báo cáo.
- **Chặng 5 (Tối Thứ Ba / Sáng Thứ Tư):** Viết `Dockerfile`, đẩy code lên GitHub + README, deploy lên Hugging Face Spaces, kiểm tra cả link HTTPS online lẫn bản chạy local dự phòng, hoàn thiện Phiếu đăng ký & slide bảo vệ.
