#!/usr/bin/env python3
"""
Train a multilingual stance classification model (mBERT/XLM-R) on Hindi + Bengali data.
Supports training on the generated Hindi dataset + Dhoroni Bengali dataset.
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.utils.class_weight import compute_class_weight

# LoRA imports (optional)
try:
    from peft import LoraConfig, get_peft_model, TaskType, PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    logger.warning("PEFT not installed. LoRA support disabled. Install with: pip install peft")
from datasets import load_dataset

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/manifests/training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Label mapping
LABEL2ID = {'Anti': 0, 'Neutral': 1, 'Pro': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Map dataset labels to our labels (dataset uses PRO/NEUTRAL/ANTI or Pro/Neutral/Anti)
STANCE_MAP = {
    'PRO': 'Pro', 'NEUTRAL': 'Neutral', 'ANTI': 'Anti',
    'Pro': 'Pro', 'Neutral': 'Neutral', 'Anti': 'Anti',
    'pro': 'Pro', 'neutral': 'Neutral', 'anti': 'Anti',
}

class StanceDataset(Dataset):
    """PyTorch Dataset for stance classification"""
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_stance_data(data_path: str) -> pd.DataFrame:
    """Load and prepare stance dataset (handles text/clean_text and stance/label columns)"""
    logger.info(f"Loading stance data from {data_path}")
    df = pd.read_csv(data_path)

    text_col = 'text' if 'text' in df.columns else ('clean_text' if 'clean_text' in df.columns else None)
    label_col = 'stance' if 'stance' in df.columns else ('label' if 'label' in df.columns else None)

    if text_col is None or label_col is None:
        raise ValueError(f"Could not find text/label columns in {data_path}")

    df = df.rename(columns={text_col: 'clean_text', label_col: 'label'})
    df['label'] = df['label'].map(STANCE_MAP).fillna(df['label'])
    df = df[df['label'].isin(LABEL2ID.keys())].copy()
    df['label_id'] = df['label'].map(LABEL2ID)

    logger.info(f"Loaded {len(df)} samples from {data_path}")
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")
    return df

def load_dhoroni_bengali(data_path: Optional[str] = None) -> pd.DataFrame:
    """Load Dhoroni Bengali dataset"""
    if data_path and Path(data_path).exists():
        logger.info(f"Loading Bengali data from local path: {data_path}")
        # Try different formats
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        elif data_path.endswith('.jsonl'):
            df = pd.read_json(data_path, lines=True)
        else:
            raise ValueError(f"Unsupported format for {data_path}")
    else:
        logger.info("Loading Dhoroni dataset from Hugging Face...")
        try:
            # Try to load from Hugging Face Hub
            dataset = load_dataset("dhoroni/bengali-stance-detection", split="train")
            df = dataset.to_pandas()
        except Exception as e:
            logger.warning(f"Could not load from HF Hub: {e}")
            logger.info("Creating synthetic Bengali samples for demonstration...")
            # Create synthetic Bengali samples aligned with stance labels
            df = create_synthetic_bengali()

    # Standardize columns
    # Expected: text column and label column
    text_col = None
    for col in ['text', 'clean_text', 'sentence', 'content']:
        if col in df.columns:
            text_col = col
            break

    label_col = None
    for col in ['label', 'stance', 'target']:
        if col in df.columns:
            label_col = col
            break

    if text_col is None or label_col is None:
        raise ValueError(f"Could not find text/label columns in Bengali data. Columns: {df.columns.tolist()}")

    df = df.rename(columns={text_col: 'clean_text', label_col: 'label'})

    # Map Bengali labels if needed
    label_mapping = {
        'against': 'Anti', 'anti': 'Anti', 'oppose': 'Anti',
        'neutral': 'Neutral', 'none': 'Neutral',
        'favor': 'Pro', 'pro': 'Pro', 'support': 'Pro', 'for': 'Pro'
    }
    df['label'] = df['label'].astype(str).str.lower().map(label_mapping).fillna(df['label'])

    # Also apply STANCE_MAP for any remaining labels
    df['label'] = df['label'].map(STANCE_MAP).fillna(df['label'])

    # Filter valid labels
    df = df[df['label'].isin(LABEL2ID.keys())].copy()
    df['label_id'] = df['label'].map(LABEL2ID)

    logger.info(f"Loaded {len(df)} Bengali samples")
    logger.info(f"Label distribution: {df['label'].value_counts().to_dict()}")

    return df

def create_synthetic_bengali() -> pd.DataFrame:
    """Create synthetic Bengali stance samples for demonstration"""
    samples = []

    # Pro-environment samples (Bengali)
    pro_texts = [
        "পরিবেশ রক্ষা আমাদের সবার দায়িত্ব। আমরা সবাই মিলে গাছ লাগানো উচিত।",
        "বায়ু দূষণ কমানোর জন্য বাতাস মান উন্নত করতে হবে। সौर শক্তি ব্যবহার করা উচিত।",
        "প্লাস্টিক দূষণ রোধের জন্য পুনর্ব্যবহারযোগ্য ব্যাগ ব্যবহার করা যাক।",
        "জলবায়ু পরিবর্তন খুব বড় সমস্যা। কার্বন নির্গমন কমাতে হবে।",
        "বন্য প্রাণী সংরক্ষণ অত্যন্ত জরুরি। বন সংরক্ষণ করলে পরিবেশ সুন্দর থাকবে।",
        "নবায়নযোগ্য শক্তির ব্যবহার বৃদ্ধি করা উচিত। কোলা জ্বালানির উপর নির্ভরতা কমাতে হবে।",
        "শহরে সবুজ জায়গা বৃদ্ধি করলে বায়ু শুদ্ধ থাকবে। ছাগলে গাছ লাগানো দরকার।",
        "নদী রক্ষা করা আমাদের নৈতিক দায়িত্ব। औद्यোগিক অবশিষ্ট নিয়ন্ত্রণ করতে হবে।",
    ]

    # Anti-environment samples (Bengali)
    anti_texts = [
        "পরিবেশ রক্ষার নামতে উন্নতির বাধা দেওয়া যাবে না। কোম্পানি চালু থাকতে দিন।",
        "গাছ কেটে কারখানা বানানো সমস্যা নেই। উন্নতি కోసం এটা দরকার।",
        "বায়ু দূষণ তো হয়নি বড় ব্যাপার। অর্থনীতি বেশি গুরুত্বপূর্ণ।",
        "প্লাস্টিক বন্ধ করলে ব্যবসায় ক্ষতি হবে। দাম বাাড়বে।",
        "জলবায়ু পরিবর্তন প্রাকৃতিক। মানুষের দোষ নয়। চিন্তার কিছু নেই।",
        "বন্য প্রাণীর জন্য মানুষকে কষ্ট দিতে হবে না। জমি মানুষের জন্য লাগে।",
        "কোলা জ্বালানি সস্তা এবং সহজ। সৌর শক্তি খুব ব্যয়বহুল।",
        "নদীতে অবশিষ্ট ফেললে কিছু হয় না। নদী স্বয়ং শুদ্ধ হয়ে যাবে।",
    ]

    # Neutral samples (Bengali)
    neutral_texts = [
        "আজ ব yangi পরিবেশ नीতি ঘোষণা করা হয়েছে। এর প্রভাব দেখা যাবে।",
        "বায়ু দূষণের মাত্রা আজ কিছুটা বেড়েছে। কারণ জানা যাচ্ছে না।",
        "সরকার নতুন সৌর বিদ্যুৎ কেন্দ্র নির্মাণ করছে। বিস্তারিত জানা যাবে পরে।",
        "গত বছরের তুলনায় এই বছরে বৃষ্টি কম পড়েছে। তথ্য সংগ্রহ করা হচ্ছে।",
        "প্লাস্টিক পুনর্ব্যবহারের নতুন পদ্ধতি গবেষণা করা হচ্ছে। ফলাফল অপেক্ষা করুন।",
        "জঙ্গল পরিসম্পত্তির লেটেস্ট রিপোর্ট প্রকাশিত হয়েছে। বিশ্লেষণ চলছে।",
        "শহরের বাতাস মান নিয়ন্ত্রণে আনা হবে বলে মন্ত্রী বলেছেন। কাজ শুরু হয়েছে।",
        "নদী রক্ষা কমিটির সভা আজ অনুষ্ঠিত হবে। সিদ্ধান্ত জানানো হবে।",
    ]

    for i, text in enumerate(pro_texts):
        samples.append({'clean_text': text, 'label': 'Pro'})
    for i, text in enumerate(anti_texts):
        samples.append({'clean_text': text, 'label': 'Anti'})
    for i, text in enumerate(neutral_texts):
        samples.append({'clean_text': text, 'label': 'Neutral'})

    df = pd.DataFrame(samples)
    logger.info(f"Created {len(df)} synthetic Bengali samples")
    return df

def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro')
    f1_weighted = f1_score(labels, predictions, average='weighted')
    return {
        'accuracy': acc,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted
    }


class WeightedTrainer(Trainer):
    """Custom Trainer with class-weighted loss for handling imbalance"""
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(model.device))
        loss = loss_fct(logits.view(-1, 3), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def train_model(
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    model_name: str = "xlm-roberta-base",
    output_dir: str = "models/stance_classifier",
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    seed: int = 42,
    use_cpu: bool = True,
    use_lora: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: Optional[List[str]] = None,
):
    """Train the stance classification model (with optional LoRA)"""

    logger.info(f"Loading tokenizer and model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification"
    )

    # Apply LoRA if requested
    if use_lora:
        if not PEFT_AVAILABLE:
            raise RuntimeError("LoRA requested but PEFT not installed. Run: pip install peft")

        if lora_target_modules is None:
            # Default target modules for XLM-RoBERTa
            lora_target_modules = ["query", "key", "value", "dense"]

        logger.info(f"Applying LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")
        logger.info(f"Target modules: {lora_target_modules}")

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
            bias="none",
            modules_to_save=["classifier"],  # Save the classification head
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Force CPU for Mac MPS memory issues
    if use_cpu:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = torch.device("cpu")
        model.to(device)
        logger.info("Using CPU for training (MPS disabled)")

    # Create datasets
    train_dataset = StanceDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = StanceDataset(val_texts, val_labels, tokenizer, max_length)

    # Compute class weights from training data
    class_weights = compute_class_weight('balanced', classes=np.unique(train_labels), y=train_labels)
    class_weights = torch.tensor(class_weights, dtype=torch.float)
    logger.info(f"Class weights: {class_weights}")

    # Training arguments - use CPU
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=learning_rate,
        logging_dir=f'{output_dir}/logs',
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        seed=seed,
        report_to="none",
        dataloader_pin_memory=False,
        use_cpu=True,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Evaluating on validation set...")
    eval_results = trainer.evaluate()
    logger.info(f"Validation results: {eval_results}")

    # Save model and tokenizer
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save label mapping
    with open(Path(output_dir) / "label_mapping.json", "w") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f)

    logger.info(f"Model saved to {output_dir}")

    return model, tokenizer, eval_results

def main():
    parser = argparse.ArgumentParser(description="Train multilingual stance classifier")
    parser.add_argument("--hindi_data", type=str, default="data/processed/hindi_stance_weakly_supervised.csv",
                        help="Path to Hindi training data")
    parser.add_argument("--bengali_data", type=str, default=None,
                        help="Path to Bengali training data (optional)")
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base",
                        help="Pretrained model name (xlm-roberta-base, bert-base-multilingual-cased)")
    parser.add_argument("--output_dir", type=str, default="models/stance_classifier",
                        help="Output directory for model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use_cpu", action="store_true", default=True, help="Force CPU training (for Mac MPS memory issues)")
    parser.add_argument("--oversample", action="store_true", help="Oversample minority classes to balance training data")
    # LoRA arguments
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA (PEFT) for parameter-efficient fine-tuning")
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--lora_target_modules", type=str, nargs="+", default=None,
                        help="LoRA target modules (e.g., query key value dense)")
    args = parser.parse_args()

    # Set seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Force CPU if requested
    if args.use_cpu:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    # Load data
    hindi_df = load_stance_data(args.hindi_data)
    bengali_df = load_dhoroni_bengali(args.bengali_data)

    # Combine datasets
    combined_df = pd.concat([hindi_df, bengali_df], ignore_index=True)
    logger.info(f"Total combined samples: {len(combined_df)}")
    logger.info(f"Combined label distribution: {combined_df['label'].value_counts().to_dict()}")

    # Split train/val
    train_df, val_df = train_test_split(
        combined_df, test_size=0.2, random_state=args.seed, stratify=combined_df['label_id']
    )

    # Oversample minority classes in training set if requested
    if args.oversample:
        max_class_count = train_df['label'].value_counts().max()
        logger.info(f"Oversampling training set to {max_class_count} samples per class...")
        oversampled_dfs = []
        for stance in train_df['label'].unique():
            cls_df = train_df[train_df['label'] == stance]
            oversampled_cls_df = cls_df.sample(n=max_class_count, replace=True, random_state=args.seed)
            oversampled_dfs.append(oversampled_cls_df)
        train_df = pd.concat(oversampled_dfs, ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        logger.info(f"Oversampled training distribution: {train_df['label'].value_counts().to_dict()}")

    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Train
    model, tokenizer, results = train_model(
        train_texts=train_df['clean_text'].tolist(),
        train_labels=train_df['label_id'].tolist(),
        val_texts=val_df['clean_text'].tolist(),
        val_labels=val_df['label_id'].tolist(),
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
        seed=args.seed,
        use_cpu=args.use_cpu,
        use_lora=args.use_lora,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=args.lora_target_modules,
    )

    # Final evaluation on val set
    logger.info("Running detailed evaluation...")
    val_dataset = StanceDataset(val_df['clean_text'].tolist(), val_df['label_id'].tolist(), tokenizer, args.max_length)
    from torch.utils.data import DataLoader
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    model.eval()
    all_preds = []
    all_labels = []
    device = torch.device("cpu")
    model.to(device)

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=['Anti', 'Neutral', 'Pro']))

    logger.info("Training complete!")

if __name__ == "__main__":
    main()