# YardVision KPI - image ringan untuk dashboard (ONNX Runtime, CPU).
# Default memakai requirements-app.txt (tanpa torch) -> image kecil, build cepat.
# Image lengkap (training/sample-check): --build-arg REQUIREMENTS=requirements.txt
FROM python:3.11-slim

ARG REQUIREMENTS=requirements-app.txt
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_AUTOINSTALL=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY requirements.txt requirements-app.txt ./
# torch CPU hanya dipasang untuk image lengkap.
RUN if [ "$REQUIREMENTS" = "requirements.txt" ] && [ -n "$TORCH_INDEX_URL" ]; then \
        pip install --index-url "$TORCH_INDEX_URL" torch==2.5.1 torchvision==0.20.1; \
    fi \
    && pip install -r "$REQUIREMENTS"

COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
