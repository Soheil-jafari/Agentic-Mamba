# syntax=docker/dockerfile:1.6

# ── Stage 1: builder — compile wheels into a user site-packages ──
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --user --no-cache-dir -r requirements.txt

# ── Stage 2: runtime — slim image with just what we need ──
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/root/.local/bin:$PATH \
    # Cloud Run sets $PORT to 8080 by default
    PORT=8080 \
    # Prevent torch from probing non-existent CUDA drivers
    CUDA_VISIBLE_DEVICES="" \
    # Default checkpoint path inside the container
    CHECKPOINT_PATH=checkpoints/mamba_rul.pt

WORKDIR /app

# Runtime libs only (libgomp is needed by torch/sklearn on slim)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python packages from the builder stage
COPY --from=builder /root/.local /root/.local

# Copy application source (respects .dockerignore)
# Copy application source (respects .dockerignore)
COPY . .

# Explicitly copy the checkpoint to guarantee it's in the image
# (defensive — catches cases where .dockerignore or build context misses it)
COPY checkpoints/mamba_rul.pt /app/checkpoints/mamba_rul.pt

# Ensure runtime directories exist
RUN mkdir -p data/raw data/processed

# Seed demo SQLite DB so /predict works out of the box on Cloud Run.
# --dataset synthetic skips the NASA download and generates data offline,
# so the build never fails on flaky external endpoints. Any host copy of
# assets.db is removed first to avoid duplicate sensor-reading inserts
# (seed_sensor_readings does not dedupe). After seeding we drop the raw
# txt files and eval-only npy arrays to keep the image small; X_train.npy
# stays because the SHAP explainer tool loads it at runtime.
RUN rm -f data/assets.db \
    && PYTHONIOENCODING=utf-8 python scripts/setup_data.py --dataset synthetic \
    && rm -rf data/raw \
    && rm -f data/processed/X_test.npy data/processed/X_val.npy \
            data/processed/y_train.npy data/processed/y_val.npy data/processed/y_test.npy

EXPOSE 8080

# Cloud Run injects $PORT at runtime — use shell form so it expands.
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
