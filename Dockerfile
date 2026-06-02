# RetailIQ — single image used by both the API and the detector services.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/app/.ultralytics \
    MPLCONFIGDIR=/tmp/mpl

# OpenCV runtime libraries (libGL + glib) — needed for `import cv2`.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first, from the official CPU wheel index. This keeps the
# image small and means ultralytics' torch dependency is already satisfied.
RUN pip install torch==2.12.0 torchvision==0.27.0 \
        --index-url https://download.pytorch.org/whl/cpu

# Python deps (layer cached unless requirements.txt changes).
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code, model weights, zone configs, dashboard, bundled samples.
COPY . .

EXPOSE 8000

# Default = API service. The detector service overrides command + workdir in
# docker-compose.yml. Dashboard paths in main.py are resolved from __file__,
# so this works regardless of working directory.
WORKDIR /app/api
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
