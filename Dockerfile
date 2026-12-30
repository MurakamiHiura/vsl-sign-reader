# Production Docker image for running VSL Sign Reader on Render.com or locally.
# Uses Python 3.14-slim so scikit-learn/numpy match the trained models/vsl_model.joblib.
FROM python:3.14-slim

# Prevent Python from writing .pyc files, flush logs immediately, and put src/ on import path.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

# Install minimal Linux graphics libraries required by OpenCV and MediaPipe.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first so Docker caches this layer across code edits.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source + trained models, download offline MediaPipe WASM/model assets
# at build time, and create a non-root user (UID 1000) for container security.
COPY . .
RUN mkdir -p /app/models \
    && python scripts/setup_assets.py \
    && useradd --create-home --uid 1000 user \
    && chown -R user:user /app

USER user

EXPOSE 7860

# Render injects a dynamic $PORT env var; default to 7860 for local `docker run`.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
