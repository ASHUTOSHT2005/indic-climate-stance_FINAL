#!/usr/bin/env python3
"""
FastAPI server for stance classification model deployment.
Run locally with: uvicorn src.api_server:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any

from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model paths
MODEL_DIR = Path("models/stance_classifier_balanced")
LABEL_MAPPING_PATH = MODEL_DIR / "label_mapping.json"

# Global model variables
model = None
tokenizer = None
device = None
id2label = None
label2id = None

app = FastAPI(
    title="Multilingual Stance Classification API",
    description="API for Hindi/Bengali climate stance classification (Pro/Neutral/Anti)",
    version="1.0.0"
)

# Enable CORS for web interface access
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


def load_model():
    """Load the trained model and tokenizer"""
    global model, tokenizer, device, id2label, label2id

    if not MODEL_DIR.exists():
        logger.error(f"Model directory not found: {MODEL_DIR}")
        raise RuntimeError("Model not found. Please train the model first.")

    logger.info(f"Loading model from {MODEL_DIR}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    # Load label mapping
    import json
    with open(LABEL_MAPPING_PATH, "r") as f:
        mapping = json.load(f)
    label2id = mapping["label2id"]
    id2label = {int(k): v for k, v in mapping["id2label"].items()}

    logger.info("Model loaded successfully!")


def predict_single(text: str) -> Dict[str, Any]:
    """Predict stance for a single text"""
    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded")

    # Tokenize
    encoding = tokenizer(
        text,
        truncation=True,
        max_length=256,
        padding='max_length',
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    # Predict
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        pred_id = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred_id].item()

    # Get all probabilities
    probabilities = {id2label[i]: probs[0][i].item() for i in range(3)}

    return {
        "label": id2label[pred_id],
        "confidence": confidence,
        "probabilities": probabilities
    }


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/")
async def root():
    return {
        "message": "Multilingual Stance Classification API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "batch_predict": "/batch_predict",
            "predict_csv": "/predict_csv",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device) if device else "unknown"
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Predict stance for a single text"""
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    result = predict_single(request.text)
    return PredictionResponse(**result)


@app.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """Predict stance for multiple texts"""
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")

    predictions = []
    for text in request.texts:
        if not text or not text.strip():
            predictions.append(PredictionResponse(
                label="Neutral",
                confidence=0.0,
                probabilities={"Anti": 0.0, "Neutral": 1.0, "Pro": 0.0}
            ))
        else:
            result = predict_single(text)
            predictions.append(PredictionResponse(**result))

    return BatchPredictionResponse(predictions=predictions)


@app.post("/predict_csv")
async def predict_csv(
    file: UploadFile = File(...),
    id_column: str = Form("Id"),
    text_column: str = Form("text"),
    group_id: str = Form("group1")
):
    """
    Predict stance for a CSV file and return output_<group_id>.csv
    Expected input columns: Id, text
    Output columns: Id, label
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # Read CSV
        content = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(content))

        # Validate columns
        if id_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{id_column}' not found in CSV")
        if text_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{text_column}' not found in CSV")

        # Predict
        results = []
        for _, row in df.iterrows():
            text = str(row[text_column]) if pd.notna(row[text_column]) else ""
            pred = predict_single(text)
            results.append({
                "Id": row[id_column],
                "label": pred["label"]
            })

        # Create output DataFrame
        output_df = pd.DataFrame(results)

        # Save to file
        output_filename = f"output_{group_id}.csv"
        output_path = Path("data/predictions") / output_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_df.to_csv(output_path, index=False)

        logger.info(f"Predictions saved to {output_path}")

        # Return file info and preview
        return {
            "status": "success",
            "output_file": str(output_path),
            "output_filename": output_filename,
            "total_predictions": len(output_df),
            "label_distribution": output_df['label'].value_counts().to_dict(),
            "preview": output_df.head(10).to_dict(orient="records")
        }

    except Exception as e:
        logger.error(f"CSV prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)