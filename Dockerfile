FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/tmp/huggingface \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120
WORKDIR /app
COPY requirements.txt .
RUN --mount=type=secret,id=ca,target=/tmp/ca.pem \
    if [ -f /tmp/ca.pem ]; then export PIP_CERT=/tmp/ca.pem; fi && \
    pip install --no-cache-dir --timeout 180 -r requirements.txt
COPY src/__init__.py src/api_server.py src/inference.py ./src/
COPY frontend/ ./frontend/
USER 1000:1000
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=5m CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health',timeout=3)"
CMD ["uvicorn", "src.api_server:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
