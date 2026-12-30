# Docker image chạy VSL Sign Reader trên Render.com hoặc máy cục bộ.
# Dùng Python 3.14-slim để bản scikit-learn/numpy khớp hoàn toàn với file models/vsl_model.joblib.
FROM python:3.14-slim

# Không tạo file .pyc thừa, xuất log ra ngay lập tức, và thêm thư mục src/ vào đường dẫn import.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

# Cài các thư viện đồ họa Linux tối thiểu mà OpenCV và MediaPipe yêu cầu.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài gói Python trước để Docker tận dụng bộ nhớ đệm (cache) khi chỉ sửa code.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Chép mã nguồn + mô hình đã train, tải sẵn tài nguyên MediaPipe ngoại tuyến lúc build,
# và tạo tài khoản không có quyền root (UID 1000) để tăng bảo mật container.
COPY . .
RUN mkdir -p /app/models \
    && python scripts/setup_assets.py \
    && useradd --create-home --uid 1000 user \
    && chown -R user:user /app

USER user

EXPOSE 7860

# Render tự truyền biến môi trường $PORT; nếu chạy cục bộ bằng `docker run` thì dùng cổng 7860.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
