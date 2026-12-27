# PHIẾU ĐĂNG KÝ ĐỀ TÀI ĐỒ ÁN

Môn học: Trí tuệ nhân tạo với Python (Đồ án cuối kỳ, 60%)  
Nhóm: Cá nhân (1 sinh viên)  
Hạn bảo vệ: Thứ Tư, 30/12/2026

1. **Tên đề tài:** Ứng dụng đọc chữ cái và chữ số Ngôn ngữ Ký hiệu Việt Nam (VSL) qua webcam laptop (VSL Live Fingerspelling Reader)
2. **Mã đề tài trong danh mục:** Tự đề xuất (kết hợp Computer Vision và LLM)
3. **Độ khó tự đánh giá:** ⭐⭐⭐
4. **NGƯỜI DÙNG CỤ THỂ:**
   - Sinh viên đang tập học VSL hoặc nhân viên quầy tiếp tân, dịch vụ cần đọc tên riêng, địa chỉ hay số điện thoại do người ký hiệu đánh vần qua webcam laptop.
   - Hiện tại họ phải dò từng ký tự trên bảng ảnh chữ cái VSL hoặc nhờ người ký hiệu viết ra giấy.
   - Ứng dụng đọc từng chữ cái/chữ số trực tiếp qua camera, ghép dần thành từ khi giữ tay yên, rồi cho phép gọi LLM thêm dấu tiếng Việt và đọc thành tiếng.
5. **DỮ LIỆU:**
   - Nguồn: Ghép hai bộ công khai là bộ từ điển video QIPEDC (Bộ GD&ĐT, tải trên Kaggle, gồm 58 video HD cho 29 chữ cái tiếng Việt và 10 chữ số `0–9` ở cả ba miền Bắc/Nam/Trung) và bộ ảnh Viet Nam Sign Language Detection v6 (ĐH Bách Khoa TP.HCM, trên Roboflow Universe, 22 chữ cái gốc).
   - Đã có trong tay chưa? ☑ Có, tổng cộng 3.204 mẫu điểm mốc 3D hợp lệ cho 39 lớp (1.031 mẫu trích từ QIPEDC và 2.173 mẫu lọc trùng theo ảnh gốc từ Roboflow v6).
   - Có được phép sử dụng không? Có. Cả hai bộ đều chia sẻ công khai (CC BY 4.0 và dữ liệu học thuật). Phần kiểm thử tự quay không lưu video lên server và không đẩy dữ liệu thô lên Git.
   - Bộ kiểm thử dự kiến: Tập `data/test/laptop_test_landmarks.csv` tự quay riêng bằng camera trước laptop (~15 mẫu mỗi lớp, tách riêng hoàn toàn khỏi tập train) cùng 113 unit/API test viết bằng `pytest`.
6. **VÌ SAO CẦN AI? Nếu không dùng AI thì giải quyết thế nào và tại sao không đủ?**
   - Tỷ lệ ngón tay từng người, góc webcam và độ nghiêng cổ tay thay đổi liên tục nên viết `if-else` theo ngưỡng góc cố định dễ hỏng khi đổi người hoặc đổi góc ngồi.
   - Mô hình học máy (`scikit-learn`) học trên 21 điểm mốc 3D chuẩn hóa theo cổ tay chịu được biến thiên dáng tay và không phụ thuộc vào nền phòng. Phần khôi phục dấu tiếng Việt và sửa lỗi đánh vần nhẹ phụ thuộc ngữ cảnh câu nên dùng thêm LLM (Gemini hoặc Groq).
7. **ĐO CHẤT LƯỢNG BẰNG GÌ?**
   - Kiểm định chéo 5-fold theo nhóm (`StratifiedGroupKFold` gom theo `source_id`, đã bỏ hậu tố `.rf.<hash>` của Roboflow) để so sánh 4 thuật toán `KNN`, `RandomForest`, `SVM (RBF)` và `MLP` theo Accuracy và Macro-F1.
   - Thử nghiệm ablation 3 mức: tọa độ thô, chuẩn hóa cổ tay/tỷ lệ, và chuẩn hóa kèm tăng cường dữ liệu 3D (lật ngang, xoay ±15°, nhiễu theo kích thước tay).
   - Chấm trên tập tự quay bằng camera trước laptop: Accuracy, Macro-F1, F1 từng lớp, Confusion Matrix, top 5 cặp chữ hay nhầm nhất, đường cong theo ngưỡng tin cậy (`0.50–0.90`) và thời gian suy luận trung bình (ms/mẫu).
8. **KIẾN TRÚC DỰ KIẾN:**
   - Xử lý dữ liệu và huấn luyện (`src/vsl/`, `scripts/`): MediaPipe `HandLandmarker` trích 21×3 `hand_world_landmarks` (mét), chuẩn hóa về gốc cổ tay và chia theo khoảng cách L2 lớn nhất, tăng cường dữ liệu chỉ trong fold train rồi xuất `models/vsl_model.joblib` (240 KB).
   - Backend FastAPI (`app/`, cổng `7860`): gồm `GET /health`, `POST /predict` (nhận 21×3 tọa độ), `POST /predict-image` (upload ảnh tối đa 10 MB), và `POST /format-text` (gọi Gemini hoặc Groq timeout 8 giây để thêm dấu tiếng Việt, lỗi hoặc thiếu key thì trả lại chữ gốc).
   - Giao diện web (`static/`): thuần HTML/CSS/JS, chạy MediaPipe cục bộ trên trình duyệt (~30 FPS) từ file đã tải sẵn để dùng được cả khi không có Wi-Fi. Có thanh giữ ổn định `800 ms` mới chốt chữ, báo "Không chắc chắn" dưới ngưỡng tin cậy và đọc tiếng Việt bằng `speechSynthesis`.
   - Đóng gói và triển khai: `Dockerfile` (`python:3.14-slim`, cổng `7860`), mã nguồn công khai trên GitHub (`https://github.com/MurakamiHiura/vsl-sign-reader`) và deploy HTTPS trên Hugging Face Spaces.
9. **PHÂN CÔNG:**

| Thành viên | Phụ trách |
|---|---|
| Cá nhân (1 sinh viên) | Làm toàn bộ từ chuẩn bị dữ liệu, train và đánh giá mô hình, viết FastAPI, giao diện web offline, bộ test `pytest`, đóng gói Docker và deploy Hugging Face Spaces. |

10. **KẾ HOẠCH TRIỂN KHAI (27/12–30/12/2026):**
    - 27–28/12: Dựng cấu trúc dự án, cài môi trường Python 3.14, viết module chuẩn hóa 3D, trích xuất QIPEDC + Roboflow v6, train so sánh 4 thuật toán (`MLP` đạt 91,82% CV accuracy), viết FastAPI, giao diện web offline, 113 test `pytest` và đẩy lên GitHub.
    - 29/12: Thử webcam trực tiếp trên laptop, quay tập kiểm thử độc lập (`collect_landmarks.py`), chạy `evaluate.py` lấy Confusion Matrix và số liệu báo cáo, thêm `GEMINI_API_KEY` và deploy lên Hugging Face Spaces.
    - 30/12: Kiểm tra lại link Hugging Face Spaces, bản chạy offline dự phòng trên laptop và hoàn thiện slide bảo vệ.

---
─────────────── PHẦN CỦA GIẢNG VIÊN ───────────────
☐ Duyệt   ☐ Duyệt có điều kiện   ☐ Yêu cầu đổi
Nhận xét: _______________________________________________
Rủi ro chính đã cảnh báo: _______________________________
