# Hugging Face Space (Docker) — hosts the 1.1 GB fine-tuned model for free.
# Build context is the PROJECT ROOT so the model files get baked in:
#   cd <project-root>
#   hf upload <username>/stance-classifier-api hf-space . --repo-type=space
# (or push these files via the web UI and let the Space download from the Hub)

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

# Free CPU Spaces get 2 vCPUs / 16 GB RAM — plenty for a 1.1 GB model on CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY hf-space/requirements.txt ./hf-space/requirements.txt
RUN pip install --no-cache-dir -r hf-space/requirements.txt

# App code
COPY hf-space/app.py ./hf-space/app.py

# Fine-tuned model (baked into the image — no download at startup)
COPY models/stance_classifier_balanced/ ./models/stance_classifier_balanced/

# HF Spaces require the app to listen on port 7860
ENV PORT=7860
EXPOSE 7860

CMD ["uvicorn", "hf-space.app:app", "--host", "0.0.0.0", "--port", "7860"]
