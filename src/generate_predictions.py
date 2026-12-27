#!/usr/bin/env python3
"""
Generate predictions for evaluation dataset (input.csv with 500 Bengali + 500 Hindi samples).
Outputs: output_<group_id>.csv with columns: Id, label
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

Path("data/manifests").mkdir(parents=True,exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/manifests/inference.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Label mappings
LABEL2ID = {'Anti': 0, 'Neutral': 1, 'Pro': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_model(model_dir: str = "models/stance_classifier_balanced"):
    """Load trained model and tokenizer"""
    model_path = Path(model_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    logger.info(f"Loading model from {model_dir}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    return model, tokenizer, device


def predict_batch(texts: List[str], model, tokenizer, device, batch_size: int = 32) -> List[Dict[str, Any]]:
    """Predict labels for a batch of texts"""
    results = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
        batch_texts = texts[i:i + batch_size]

        # Tokenize
        encodings = tokenizer(
            batch_texts,
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors='pt'
        )

        input_ids = encodings['input_ids'].to(device)
        attention_mask = encodings['attention_mask'].to(device)

        # Predict
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            pred_ids = torch.argmax(probs, dim=-1).cpu().numpy()
            confidences = torch.max(probs, dim=-1).values.cpu().numpy()

        # Convert to labels
        for k, (pred_id, conf) in enumerate(zip(pred_ids, confidences)):
            results.append({
                "label": ID2LABEL[pred_id],
                "confidence": float(conf),
                "probabilities": {ID2LABEL[j]: float(probs[k][j]) for j in range(3)}
            })

    return results


def main():
    parser = argparse.ArgumentParser(description="Generate predictions for evaluation dataset")
    parser.add_argument("--input", type=str, default="data/evaluation/input.csv",
                        help="Path to input CSV file (columns: Id, text)")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to output CSV file (default: output_<group_id>.csv)")
    parser.add_argument("--group_id", type=str, default="group1",
                        help="Group ID for output filename")
    parser.add_argument("--model_dir", type=str, default="models/stance_classifier_balanced",
                        help="Path to trained model directory")
    parser.add_argument("--id_column", type=str, default="Id",
                        help="Name of ID column in input CSV")
    parser.add_argument("--text_column", type=str, default="text",
                        help="Name of text column in input CSV")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for inference")
    args = parser.parse_args()

    # Determine output filename
    if args.output is None:
        output_filename = f"output_{args.group_id}.csv"
        output_path = Path("data/predictions") / output_filename
    else:
        output_path = Path(args.output)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load input data
    logger.info(f"Loading input data from {args.input}...")
    if not Path(args.input).exists():
        logger.error(f"Input file not found: {args.input}")
        logger.info("Creating sample input.csv for demonstration...")
        create_sample_input(args.input)

    df = pd.read_csv(args.input)
    logger.info(f"Loaded {len(df)} samples")

    # Validate columns
    if args.id_column not in df.columns:
        raise ValueError(f"Column '{args.id_column}' not found. Available columns: {df.columns.tolist()}")
    if args.text_column not in df.columns:
        raise ValueError(f"Column '{args.text_column}' not found. Available columns: {df.columns.tolist()}")

    # Load model
    model, tokenizer, device = load_model(args.model_dir)

    # Predict
    texts = df[args.text_column].astype(str).fillna("").tolist()
    logger.info("Generating predictions...")
    predictions = predict_batch(texts, model, tokenizer, device, args.batch_size)

    # Create output DataFrame
    output_df = pd.DataFrame({
        args.id_column: df[args.id_column].values,
        "label": [p["label"] for p in predictions]
    })

    # Validate IDs match exactly
    if not output_df[args.id_column].equals(df[args.id_column]):
        raise ValueError("Output IDs do not match input IDs!")

    # Save
    output_df.to_csv(output_path, index=False)
    logger.info(f"Predictions saved to {output_path}")
    logger.info(f"Total predictions: {len(output_df)}")
    logger.info(f"Label distribution: {output_df['label'].value_counts().to_dict()}")

    # Print summary
    print(f"\n=== Prediction Summary ===")
    print(f"Input file: {args.input}")
    print(f"Output file: {output_path}")
    print(f"Total samples: {len(output_df)}")
    print(f"Label distribution: {output_df['label'].value_counts().to_dict()}")
    print(f"Mean confidence: {sum(p['confidence'] for p in predictions) / len(predictions):.4f}")


def create_sample_input(output_path: str):
    """Create a sample input.csv for testing (500 Hindi + 500 Bengali)"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    import random

    # Sample Hindi texts (climate/environment related)
    hindi_texts = [
        "जलवायु परिवर्तन एक गंभीर समस्या है जिसका समाधान हमें मिलकर करना होगा।",
        "वायु प्रदूषण से दिल्ली की हवा बहुत खराब हो गई है।",
        "प्लास्टिक कचरा नदियों को प्रदूषित कर रहा है।",
        "सौर ऊर्जा भविष्य की ऊर्जा है, हमें इस पर निवेश करना चाहिए।",
        "वनों की कटाई से जैव विविधता खतरे में है।",
        "सरकार ने नई पर्यावरण नीति की घोषणा की है।",
        "ग्लोबल वार्मिंग के कारण ग्लेशियर पिघल रहे हैं।",
        "इलेक्ट्रिक वाहन प्रदूषण कम करने में मदद कर सकते हैं।",
        "नदी सफाई अभियान से यमुना नदी में सुधार आया है।",
        "कार्बन उत्सर्जन कम करने के लिए उद्योगों को नियम मानने होंगे।",
    ] * 50  # 500 samples

    # Sample Bengali texts
    bengali_texts = [
        "জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা যা সমাধান করতে হবে।",
        "বায়ু দূষণ থেকে ঢাকার বায়ু খুব খারাপ হয়ে গেছে।",
        "প্লাস্টিক কচরা নদীকে দূষিত করছে।",
        "সৌর শক্তি ভবিষ্যতের শক্তি, এতে বিনিয়োগ করা উচিত।",
        "বন কাটা থেকে জীববৈচিত্র্য আপ Baixos।",
        "সরকার নতুন পরিবেশ নীতি ঘোষণা করেছে।",
        "গ্লোবাল ওয়ার্মিংয়ের কারণে হিমনদ গলে যাচ্ছে।",
        "বৈদ্যুতিক গাড়ি দূষণ কমানোর সাহায্য করতে পারে।",
        "নদী পরিষ্কার অভিযান থেকে যমুনা নদীতে উন্নতি হয়েছে।",
        "কার্বন নির্গমন কমাতে শিল্পকেন্দ্রগুলোকে নিয়ম মানতে হবে।",
    ] * 50  # 500 samples

    # Combine
    all_texts = hindi_texts + bengali_texts
    ids = [f"HIN_{i:04d}" for i in range(500)] + [f"BEN_{i:04d}" for i in range(500)]

    df = pd.DataFrame({"Id": ids, "text": all_texts})
    df.to_csv(output_path, index=False)
    logger.info(f"Created sample input.csv with {len(df)} samples at {output_path}")


if __name__ == "__main__":
    main()