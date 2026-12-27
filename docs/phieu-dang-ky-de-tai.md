# PHIẾU ĐĂNG KÝ ĐỀ TÀI ĐỒ ÁN

**Môn học:** Trí tuệ nhân tạo với Python (Đồ án cuối kỳ — 60%)  
**Nhóm:** Cá nhân (1 sinh viên)  
**Hạn bảo vệ:** Thứ Tư, 30/12/2026

1. **Tên đề tài:** Ứng dụng đọc chữ cái và chữ số Ngôn ngữ Ký hiệu Việt Nam (VSL) qua webcam laptop (*VSL Live Fingerspelling Reader*)
2. **Mã đề tài trong danh mục:** Tự đề xuất (kết hợp Computer Vision + LLM)
3. **Độ khó tự đánh giá:** ⭐⭐⭐
4. **NGƯỜI DÙNG CỤ THỂ:**
   - **Đối tượng:** Sinh viên mới học VSL hoặc nhân viên tiếp tân, quầy dịch vụ cần đọc tên riêng, địa chỉ, số điện thoại hay mã số được đánh vần bằng thủ ngữ trên webcam laptop.
   - **Cách họ đang làm hiện tại:** Phải mở bảng ảnh chữ cái VSL tra từng ký tự hoặc nhờ người ký hiệu làm chậm lại, viết ra giấy.
   - **Sản phẩm giúp được gì:** Tự nhận diện từng chữ cái/chữ số trực tiếp qua camera, ghép dần thành từ khi giữ tay ổn định và có nút nhờ LLM thêm dấu tiếng Việt + đọc to, giúp đọc nhanh hơn và đỡ nhầm chữ.
5. **DỮ LIỆU:**
   - **Nguồn:** Kết hợp hai bộ dữ liệu VSL công khai là bộ từ điển video **QIPEDC** (Bộ GD&ĐT trên Kaggle — 58 video HD của đủ 29 chữ cái tiếng Việt và 10 chữ số `0–9`, gồm các biến thể vùng miền Bắc/Nam/Trung) và bộ ảnh **Viet Nam Sign Language Detection v6** (ĐH Bách Khoa TP.HCM trên Roboflow Universe — 22 chữ cái gốc).
   - **Đã có trong tay chưa?** ☑ Có, số lượng: **3.204 mẫu điểm mốc 3D hợp lệ** trên 39 lớp (1.031 mẫu trích từ QIPEDC + 2.173 mẫu lọc trùng theo ảnh gốc từ Roboflow v6).
   - **Có được phép sử dụng không?** Có — cả hai đều là dữ liệu công khai (CC BY 4.0 / nguồn học thuật); phần test tự quay cá nhân không lưu video lên server và không đưa dữ liệu thô lên Git.
   - **Bộ kiểm thử dự kiến:** Quay tập kiểm thử độc lập trên camera trước của laptop (`data/test/laptop_test_landmarks.csv`, ~15 mẫu/lớp, tách hoàn toàn khỏi tập train) kết hợp bộ 113 unit/API test bằng `pytest`.
6. **VÌ SAO CẦN AI? Nếu không dùng AI thì giải quyết thế nào và tại sao không đủ?**
   - Bàn tay mỗi người có tỷ lệ ngón khác nhau, góc quay webcam và độ nghiêng cổ tay cũng thay đổi liên tục nên viết `if-else` theo ngưỡng góc cứng rất dễ sai khi đổi người hoặc đổi ánh sáng.
   - Dùng mô hình học máy (`scikit-learn`) trên 21 điểm mốc 3D đã chuẩn hóa theo cổ tay giải quyết tốt sự biến thiên dáng tay và không bị ảnh hưởng bởi phông nền phòng; còn phần thêm dấu tiếng Việt và sửa lỗi đánh vần nhẹ thì luật cứng không đoán ngữ cảnh được nên cần LLM (`Gemini`/`Groq`).
7. **ĐO CHẤT LƯỢNG BẰNG GÌ?**
   - Kiểm định chéo 5-fold theo nhóm (`StratifiedGroupKFold` gom theo `source_id` sau khi bỏ hậu tố `.rf.<hash>` của Roboflow) để so sánh 4 mô hình `KNN`, `RandomForest`, `SVM (RBF)` và `MLP` theo **Accuracy** và **Macro-F1**.
   - So sánh trước/sau (ablation 3 mức): tọa độ thô vs chuẩn hóa cổ tay/tỷ lệ vs chuẩn hóa + tăng cường dữ liệu 3D (lật ngang, xoay ±15°, nhiễu theo kích thước tay).
   - Chấm độc lập trên tập tự quay bằng camera trước laptop: **Accuracy**, **Macro-F1**, **F1 từng lớp**, **Confusion Matrix**, top 5 cặp chữ hay nhầm nhất, bảng đánh đổi theo ngưỡng tin cậy (`0.50–0.90`) và độ trễ suy luận (ms/mẫu).
8. **KIẾN TRÚC DỰ KIẾN:**
   - **Xử lý dữ liệu & huấn luyện (`src/vsl/`, `scripts/`):** Dùng `mediapipe.tasks.python.vision.HandLandmarker` lấy 21×3 `hand_world_landmarks` (mét), chuẩn hóa về gốc cổ tay và chia cho khoảng cách L2 lớn nhất, tăng cường dữ liệu chỉ trong fold train rồi xuất `models/vsl_model.joblib` (~240 KB).
   - **Backend FastAPI (`app/`, cổng `7860`):** Gồm `GET /health`, `POST /predict` (nhận 21×3 tọa độ), `POST /predict-image` (upload ảnh kiểm thử, có giới hạn 10 MB), và `POST /format-text` (gọi Gemini/Groq timeout 8s để thêm dấu tiếng Việt, khi mất mạng hoặc thiếu key tự trả nguyên văn bản gốc).
   - **Giao diện web tối giản (`static/`):** Thuần HTML/CSS/JS không cần build, chạy MediaPipe cục bộ trên trình duyệt (~30 FPS) từ tài nguyên đã tải sẵn về máy (dùng được cả khi offline lúc bảo vệ). Có cơ chế giữ ổn định `800 ms` mới chốt chữ (`Hold-to-Commit`), báo `"Không chắc chắn"` dưới ngưỡng tin cậy, và đọc tiếng Việt bằng `speechSynthesis`.
   - **Đóng gói & triển khai:** Đóng gói bằng `Dockerfile` (`python:3.14-slim`, cổng `7860`), mã nguồn đẩy lên GitHub (`https://github.com/MurakamiHiura/vsl-sign-reader`) và deploy bản public HTTPS trên Hugging Face Spaces.
9. **PHÂN CÔNG:**

| Thành viên | Phụ trách |
|---|---|
| Cá nhân (1 sinh viên) | Thực hiện toàn bộ từ thu thập & trích xuất dữ liệu, train và đánh giá mô hình, viết FastAPI + giao diện web offline, viết test `pytest`, đóng gói Docker và deploy Hugging Face Spaces. |

10. **KẾ HOẠCH TRIỂN KHAI (27/12 → 30/12/2026):**
    - **27–28/12:** Dựng khung dự án, cài môi trường Python 3.14, viết module chuẩn hóa 3D, trích xuất dữ liệu QIPEDC + Roboflow v6, train so sánh 4 thuật toán (`MLP` đạt 91,82% CV accuracy), hoàn thiện FastAPI, giao diện web offline, 113 test `pytest` và đẩy lên GitHub.
    - **29/12:** Test trực tiếp trên camera trước laptop, quay tập kiểm thử độc lập (`collect_landmarks.py`), chạy `evaluate.py` lấy Confusion Matrix và số liệu báo cáo, gắn `GEMINI_API_KEY` và deploy lên Hugging Face Spaces.
    - **30/12:** Kiểm tra lại link Hugging Face Spaces + bản chạy offline dự phòng trên laptop và hoàn thiện slide bảo vệ.

---
─────────────── PHẦN CỦA GIẢNG VIÊN ───────────────
☐ Duyệt   ☐ Duyệt có điều kiện   ☐ Yêu cầu đổi
Nhận xét: _______________________________________________
Rủi ro chính đã cảnh báo: _______________________________
