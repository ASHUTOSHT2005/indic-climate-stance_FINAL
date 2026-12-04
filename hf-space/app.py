#!/usr/bin/env python3
"""
Standalone FastAPI app for the Hugging Face Space.

Serves the same endpoints as src/api_server.py (/, /health, /predict,
/batch_predict, /predict_csv) but is self-contained: it downloads the
fine-tuned model from the HF Hub at startup instead of reading it from a
local models/ directory, and it never writes to disk (Spaces have an
ephemeral filesystem).

Deployed via hf-space/Dockerfile — see DEPLOY.md.
"""

import io
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import snapshot_download
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Where the fine-tuned model lives on the Hub — override with env var if you
# re-train and upload a new model under a different repo id.
MODEL_REPO_ID = os.environ.get(
    "MODEL_REPO_ID", "YOUR_HF_USERNAME/stance-classifier-balanced"
)

# Some free Spaces expose a different port / base path via env vars
PORT = int(os.environ.get("PORT", "7860"))

model = None
tokenizer = None
device = None
id2label: Dict[int, str] = {}


def load_model() -> None:
    """Download the fine-tuned model from the HF Hub and load it."""
    global model, tokenizer, device, id2label

    logger.info(f"Downloading/loading model from Hub repo: {MODEL_REPO_ID}")
    model_dir = snapshot_download(repo_id=MODEL_REPO_ID)
    logger.info(f"Model files at: {model_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    mapping_path = os.path.join(model_dir, "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path) as f:
            mapping = json.load(f)
        id2label = {int(k): v for k, v in mapping["id2label"].items()}
    else:
        # Fall back to the labels baked into the model config
        id2label = {int(k): v for k, v in model.config.id2label.items()}

    logger.info(f"Model loaded. Labels: {id2label}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Multilingual Stance Classification API",
    description="Hindi/Bengali climate stance classification (Pro/Neutral/Anti)",
    version="1.0.0",
)

# Spaces embed the app in an iframe, so CORS must be fully open
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    text: str


class BatchPredictionRequest(BaseModel):
    texts: List[str]


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]


class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]


def predict_single(text: str) -> Dict[str, Any]:
    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded")

    encoding = tokenizer(
        text,
        truncation=True,
        max_length=256,
        padding="max_length",
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(
            input_ids=encoding["input_ids"].to(device),
            attention_mask=encoding["attention_mask"].to(device),
        )
        probs = torch.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()

    probabilities = {id2label[i]: probs[0][i].item() for i in range(len(id2label))}

    return {
        "label": id2label[pred_id],
        "confidence": confidence,
        "probabilities": probabilities,
    }


@app.get("/")
async def root():
    return {
        "message": "Multilingual Stance Classification API",
        "version": "1.0.0",
        "model_repo": MODEL_REPO_ID,
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/batch_predict",
            "predict_csv": "/predict_csv",
            "health": "/health",
        },
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device) if device else "unknown",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return PredictionResponse(**predict_single(request.text))


@app.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")

    predictions = []
    for text in request.texts:
        if not text or not text.strip():
            predictions.append(
                PredictionResponse(
                    label="Neutral",
                    confidence=0.0,
                    probabilities={"Anti": 0.0, "Neutral": 1.0, "Pro": 0.0},
                )
            )
        else:
            predictions.append(PredictionResponse(**predict_single(text)))

    return BatchPredictionResponse(predictions=predictions)


@app.post("/predict_csv")
async def predict_csv(
    file: UploadFile = File(...),
    id_column: str = Form("Id"),
    text_column: str = Form("text"),
    group_id: str = Form("group1"),
):
    """Predict stance for a CSV file; returns stats + preview (no disk writes)."""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))

        if id_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{id_column}' not found in CSV")
        if text_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{text_column}' not found in CSV")

        results = []
        for _, row in df.iterrows():
            text = str(row[text_column]) if pd.notna(row[text_column]) else ""
            pred = predict_single(text)
            results.append({"Id": row[id_column], "label": pred["label"]})

        output_df = pd.DataFrame(results)
        logger.info(
            f"CSV prediction complete ({group_id}): {len(output_df)} rows, "
            f"distribution: {output_df['label'].value_counts().to_dict()}"
        )

        return {
            "status": "success",
            "output_filename": f"output_{group_id}.csv",
            "total_predictions": len(output_df),
            "label_distribution": output_df["label"].value_counts().to_dict(),
            "preview": output_df.head(10).to_dict(orient="records"),
            # Full Id,label CSV as a downloadable data URI (Spaces have no
            # persistent disk, so the file is returned instead of saved)
            "csv_download": (
                "data:text/csv;base64,"
                + __import__("base64").b64encode(
                    output_df.to_csv(index=False).encode("utf-8")
                ).decode("ascii")
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"CSV prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
