# PHIẾU ĐĂNG KÝ ĐỀ TÀI ĐỒ ÁN

**Môn học:** Trí tuệ nhân tạo với Python (Đồ án cuối kỳ — 60%)  
**Nhóm:** Cá nhân (1 thành viên) · **Thành viên:** Sinh viên tự đề xuất  
**Hạn bảo vệ:** Thứ Tư, 30/12/2026

---

1. **Tên đề tài:** Hệ thống đọc chữ cái Ngôn ngữ Ký hiệu Việt Nam (VSL) theo thời gian thực (*VSL Live Fingerspelling Reader*)
2. **Mã đề tài trong danh mục (hoặc "Tự đề xuất"):** Tự đề xuất (hướng kết hợp Computer Vision + LLM)
3. **Độ khó tự đánh giá:** ⭐⭐⭐
4. **NGƯỜI DÙNG CỤ THỂ:**
   - **Đối tượng:** Sinh viên, người mới học VSL hoặc nhân viên tiếp tân/dịch vụ (người nghe) cần đọc tên riêng, địa chỉ hoặc từ ngắn được đánh vần bằng thủ ngữ VSL qua webcam laptop.
   - **Hiện tại họ làm việc này bằng cách nào?** Tra bảng chữ cái tĩnh thủ công hoặc nhờ người ký hiệu lặp lại nhiều lần/viết ra giấy.
   - **Sản phẩm giúp họ tiết kiệm được gì?** Tự động nhận diện từng chữ cái theo thời gian thực trên webcam, ghép thành từ/cụm từ ổn định và tùy chọn khôi phục dấu tiếng Việt để đọc/nghe trực tiếp, giảm thời gian giao tiếp và sai sót khi đọc đánh vần.
5. **DỮ LIỆU:**
   - **Nguồn:** Bộ dữ liệu bảng chữ cái tĩnh VSL công khai trên Roboflow Universe (ví dụ: *Viet Nam Sign Language Detection*) hoặc Kaggle (~22–24 lớp chữ cái tĩnh), kết hợp tập tự quay bằng camera trước laptop (`data/test/laptop_test_landmarks.csv`).
   - **Đã có trong tay chưa?** ☐ Có, số lượng: ______  ☑ Chưa, dự kiến có ngày: 28/12/2026 (tải và kiểm tra audit ở Chặng 1 trước khi huấn luyện).
   - **Có được phép sử dụng không?** Có — dữ liệu công khai cho mục đích học thuật/nghiên cứu và dữ liệu tự quay cá nhân có kiểm soát quyền riêng tư (không lưu video webcam lên server, không đưa dữ liệu thô lên Git).
   - **Bộ kiểm thử dự kiến:** Tập `data/test/laptop_test_landmarks.csv` tự quay riêng từ camera trước laptop (~15–20 khung hình `hand_world_landmarks` cho mỗi lớp ở nhiều góc/khoảng cách, tách biệt hoàn toàn với tập train để kiểm thử zero-shot không rò rỉ dữ liệu) cùng bộ kiểm thử tự động `pytest`.
6. **VÌ SAO CẦN AI? Nếu không dùng AI thì giải quyết thế nào và tại sao không đủ?**
   - Hình dáng bàn tay thay đổi liên tục theo kích thước tay từng người, góc camera, độ cong khớp ngón tay và điều kiện ánh sáng — không thể viết bằng các lệnh `if-else` ngưỡng góc cố định.
   - Mô hình học máy huấn luyện trên tọa độ khung xương bàn tay 3D đã chuẩn hóa (`hand_world_landmarks` 21×3 theo mét) giúp khái quát hóa tốt theo nhiều người dùng và phông nền, đồng thời tầng LLM (`Gemini`/`Groq`) xử lý phần khôi phục dấu tiếng Việt và sửa lỗi chính tả nhẹ mà luật cứng không bao quát được.
7. **ĐO CHẤT LƯỢNG BẰNG GÌ?**
   - Kiểm định chéo 5-fold theo nhóm (`GroupKFold` theo `source_id` đã loại bỏ hậu tố tăng cường dữ liệu) để so sánh 4 thuật toán (`KNN`, `RandomForest`, `SVC`, `MLPClassifier`) theo **Accuracy** và **Macro-F1**.
   - Thí nghiệm so sánh trước/sau (ablation 3 mức): tọa độ thô vs chuẩn hóa cổ tay/tỷ lệ vs chuẩn hóa + tăng cường dữ liệu.
   - Đánh giá độc lập trên tập kiểm thử laptop chưa từng thấy: **Accuracy**, **Macro-F1**, **F1 từng lớp**, **ma trận nhầm lẫn (confusion matrix)**, phân tích top 5 cặp chữ hay nhầm nhất, khảo sát ngưỡng tin cậy (`0.50–0.90`, mặc định `0.70`) và đo **độ trễ suy luận (ms)** / FPS thực tế.
8. **KIẾN TRÚC DỰ KIẾN:**
   - **Pipeline dữ liệu & mô hình (`src/vsl/`, `scripts/`):** Dùng `mediapipe.tasks.python.vision.HandLandmarker` trích xuất 21 điểm 3D `hand_world_landmarks`; chuẩn hóa bất biến vị trí (trừ tọa độ cổ tay) và bất biến kích thước (chia L2 max norm); tăng cường dữ liệu chỉ trong fold train (lật ngang, xoay ±15°, nhiễu Gaussian); huấn luyện `scikit-learn` và xuất `models/vsl_model.joblib`.
   - **Backend API (`app/` — FastAPI cổng `7860`):** `GET /health`, `POST /predict` (nhận 21×3 `hand_world_landmarks`), `POST /predict-image` (nhận ảnh upload, chạy OpenCV + MediaPipe Python), `POST /format-text` (gọi `Gemini`/`Groq` qua `httpx` timeout 8s khôi phục dấu tiếng Việt kèm fallback an toàn về văn bản thô).
   - **Giao diện người dùng (`static/`):** HTML/JS/CSS thuần (không cần Node/build), chạy `@mediapipe/tasks-vision` cục bộ 100% offline từ `static/vendor/mediapipe/` và `static/models/hand_landmarker.task`; vẽ khung xương 2D lên `<canvas>` (~30 FPS) và gửi `worldLandmarks` tới `/predict` với cơ chế giữ ổn định (`hold-to-commit` 800ms, ngưỡng 0.70, chống lặp chữ).
   - **Đóng gói & triển khai:** `Dockerfile` (`python:3.14-slim`, cổng `7860`) chạy cục bộ tại `http://localhost:7860` và deploy lên Hugging Face Spaces (HTTPS cho webcam).
9. **PHÂN CÔNG:**

| Thành viên | Phụ trách |
|---|---|
| Cá nhân (1 thành viên) | Toàn bộ quy trình: chuẩn bị & audit dữ liệu VSL, trích xuất & chuẩn hóa landmark, huấn luyện & đánh giá mô hình, xây dựng FastAPI backend + tích hợp LLM fallback, giao diện HTML/JS offline, kiểm thử `pytest`, đóng gói Docker & triển khai Hugging Face Spaces. |

10. **KẾ HOẠCH TRIỂN KHAI (Nước rút 2,5 ngày: Tối CN 27/12 → Thứ Tư 30/12/2026):**
    - **Chặng 1 (Sáng Thứ Hai 28/12):** Dựng khung dự án, tải & kiểm tra bộ dữ liệu VSL công khai (tạo `reports/pose_reference.png`), trích xuất điểm mốc 3D ra CSV.
    - **Chặng 2 (Chiều Thứ Hai 28/12):** Chuẩn hóa + tăng cường dữ liệu, huấn luyện & so sánh 4 thuật toán ML + ablation, xuất `models/vsl_model.joblib`.
    - **Chặng 3 (Tối Thứ Hai 28/12 – Sáng Thứ Ba 29/12):** Xây dựng FastAPI backend (`/health`, `/predict`, `/predict-image`, `/format-text`) + viết toàn bộ bộ test `pytest`.
    - **Chặng 4 (Chiều Thứ Ba 29/12):** Hoàn thiện giao diện HTML/JS webcam trực tiếp + thanh giữ chữ, tự quay tập test camera trước laptop, chạy `scripts/evaluate.py` xuất biểu đồ & số liệu báo cáo.
    - **Chặng 5 (Tối Thứ Ba 29/12 – Sáng Thứ Tư 30/12):** Viết `Dockerfile`, đẩy mã nguồn lên GitHub + `README.md`, deploy lên Hugging Face Spaces, kiểm tra cả link HTTPS online lẫn bản chạy local dự phòng và hoàn thiện tài liệu bảo vệ.

---
─────────────── PHẦN CỦA GIẢNG VIÊN ───────────────
☐ Duyệt   ☐ Duyệt có điều kiện   ☐ Yêu cầu đổi
Nhận xét: _______________________________________________
Rủi ro chính đã cảnh báo: _______________________________
