# Production image: the web app + model inference.
# The MODEL is NOT inside the image: the app downloads the approved "champion"
# version from the MLflow registry when it starts. So one image can serve any
# model version, and a new model needs no new image.

# ---------- stage 1: build the Python environment ----------
FROM python:3.14-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# CPU-only PyTorch first (much smaller than the default CUDA build)
RUN pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt \
 # ultralytics pulls the GUI build of OpenCV (needs libGL); a server only needs the headless one
 && pip uninstall -y opencv-python \
 && pip install "opencv-python-headless<5"

# our package (src/tajweed), installed into the venv
COPY pyproject.toml .
COPY src ./src
RUN pip install --no-deps .

# ---------- stage 2: the slim runtime image ----------
FROM python:3.14-slim

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_AUTOINSTALL=false \
    MPLCONFIGDIR=/tmp/matplotlib

# run as a normal user, not root
RUN useradd --create-home --uid 1000 app
COPY --from=builder /opt/venv /opt/venv

WORKDIR /srv
COPY --chown=app:app app ./app
COPY --chown=app:app samples ./samples

USER app
EXPOSE 8000

# the platform can restart/stop routing to a container whose model is not ready
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/ready', timeout=4)" || exit 1

# PORT comes from the platform (Azure / Render / Cloud Run set it); default 8000
# --no-access-log: the app logs every request itself, as JSON with its request_id
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
