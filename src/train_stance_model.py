"""
Train a multilingual stance classification model (mBERT/XLM-R) on Hindi + Bengali data.
Requires separate labelled Hindi and Bengali training pools.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

if __package__:
    from .training_data import prepare, split_groups
else:
    from training_data import prepare, split_groups
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

# LoRA imports (optional)
try:
    from peft import LoraConfig, TaskType, get_peft_model

    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


Path("data/manifests").mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("data/manifests/training.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# Label mapping
LABEL2ID = {"Anti": 0, "Neutral": 1, "Pro": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Map dataset labels to our labels (dataset uses PRO/NEUTRAL/ANTI or Pro/Neutral/Anti)
STANCE_MAP = {
    "PRO": "Pro",
    "NEUTRAL": "Neutral",
    "ANTI": "Anti",
    "Pro": "Pro",
    "Neutral": "Neutral",
    "Anti": "Anti",
    "pro": "Pro",
    "neutral": "Neutral",
    "anti": "Anti",
}


class StanceDataset(Dataset):
    """PyTorch Dataset for stance classification"""

    def __init__(
        self, texts: list[str], labels: list[int], tokenizer, max_length: int = 256
    ):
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
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_stance_data(data_path, language):
    df = pd.read_csv(data_path, keep_default_na=False)
    for field, options in (
        ("clean_text", ("clean_text", "text", "sentence", "content")),
        ("label", ("label", "stance", "target")),
    ):
        col = next((v for v in options if v in df), None)
        if not col:
            raise ValueError(f"Missing {field} in {data_path}")
        df[field] = df[col]
    labels = {
        "against": "Anti",
        "oppose": "Anti",
        "none": "Neutral",
        "favor": "Pro",
        "favour": "Pro",
        "support": "Pro",
        "for": "Pro",
        "anti": "Anti",
        "neutral": "Neutral",
        "pro": "Pro",
    }
    df["label"] = df.label.astype(str).str.strip().str.lower().map(labels)
    if df.label.isna().any():
        raise ValueError(f"Unknown stance label in {data_path}")
    df["label_id"] = df.label.map(LABEL2ID)
    df["language"] = language
    return df


def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average="macro")
    f1_weighted = f1_score(labels, predictions, average="weighted")
    return {"accuracy": acc, "f1_macro": f1_macro, "f1_weighted": f1_weighted}


class WeightedTrainer(Trainer):
    """Custom Trainer with class-weighted loss for handling imbalance"""

    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(model.device))
        loss = loss_fct(logits.view(-1, 3), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def train_model(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    model_name: str = "xlm-roberta-base",
    output_dir: str = "models/stance_classifier_balanced",
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    seed: int = 42,
    use_cpu: bool = False,
    use_lora: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: list[str] | None = None,
):
    """Train the stance classification model (with optional LoRA)"""

    logger.info(f"Loading tokenizer and model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
    )

    # Apply LoRA if requested
    if use_lora:
        if not PEFT_AVAILABLE:
            raise RuntimeError(
                "LoRA requested but PEFT not installed. Run: pip install peft"
            )

        if lora_target_modules is None:
            # Default target modules for XLM-RoBERTa
            lora_target_modules = ["query", "key", "value", "dense"]

        logger.info(
            f"Applying LoRA: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}"
        )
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
    class_weights = compute_class_weight(
        "balanced", classes=np.unique(train_labels), y=train_labels
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)
    logger.info(f"Class weights: {class_weights}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=learning_rate,
        save_total_limit=2,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        seed=seed,
        report_to="none",
        dataloader_pin_memory=False,
        use_cpu=use_cpu,
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info("Starting training...")
    trainer.train()

    logger.info("Evaluating on validation set...")
    eval_results = trainer.evaluate()
    logger.info(f"Validation results: {eval_results}")

    # Save model and tokenizer
    if use_lora:
        model = model.merge_and_unload()
        model.save_pretrained(output_dir, safe_serialization=True)
    else:
        trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save label mapping
    with open(Path(output_dir) / "label_mapping.json", "w") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f)

    logger.info(f"Model saved to {output_dir}")

    return model, tokenizer, eval_results


def main():
    parser = argparse.ArgumentParser(description="Train multilingual stance classifier")
    parser.add_argument(
        "--hindi_data", type=str, required=True, help="Path to Hindi training data"
    )
    parser.add_argument(
        "--bengali_data",
        type=str,
        required=True,
        help="Path to genuine labelled Bengali data",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="xlm-roberta-base",
        help="Pretrained model name (xlm-roberta-base, bert-base-multilingual-cased)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/stance_classifier_balanced",
        help="Output directory for model",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument(
        "--max_length", type=int, default=256, help="Max sequence length"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        default=False,
        help="Force CPU training (for Mac MPS memory issues)",
    )
    parser.add_argument(
        "--oversample",
        action="store_true",
        help="Oversample minority classes to balance training data",
    )
    # LoRA arguments
    parser.add_argument(
        "--use_lora",
        action="store_true",
        help="Use LoRA (PEFT) for parameter-efficient fine-tuning",
    )
    parser.add_argument("--lora_r", type=int, default=8, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=None,
        help="LoRA target modules (e.g., query key value dense)",
    )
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

    combined = prepare(
        pd.concat(
            [
                load_stance_data(args.hindi_data, "hi"),
                load_stance_data(args.bengali_data, "bn"),
            ],
            ignore_index=True,
        )
    )
    train_df, val_df = split_groups(combined, args.seed)
    for partition in (train_df, val_df):
        if set(partition.language) != {"hi", "bn"} or set(partition.label) != set(
            LABEL2ID
        ):
            raise ValueError(
                "Need both languages and all three labels in each partition. Collect more independent examples."
            )

    # Oversample minority classes in training set if requested
    if args.oversample:
        max_class_count = train_df["label"].value_counts().max()
        logger.info(
            f"Oversampling training set to {max_class_count} samples per class..."
        )
        oversampled_dfs = []
        for stance in train_df["label"].unique():
            cls_df = train_df[train_df["label"] == stance]
            oversampled_cls_df = cls_df.sample(
                n=max_class_count, replace=True, random_state=args.seed
            )
            oversampled_dfs.append(oversampled_cls_df)
        train_df = (
            pd.concat(oversampled_dfs, ignore_index=True)
            .sample(frac=1, random_state=args.seed)
            .reset_index(drop=True)
        )
        logger.info(
            f"Oversampled training distribution: {train_df['label'].value_counts().to_dict()}"
        )

    logger.info(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Train
    model, tokenizer, _results = train_model(
        train_texts=train_df["clean_text"].tolist(),
        train_labels=train_df["label_id"].tolist(),
        val_texts=val_df["clean_text"].tolist(),
        val_labels=val_df["label_id"].tolist(),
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
    val_dataset = StanceDataset(
        val_df["clean_text"].tolist(),
        val_df["label_id"].tolist(),
        tokenizer,
        args.max_length,
    )
    from torch.utils.data import DataLoader

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    model.eval()
    all_preds = []
    all_labels = []
    device = torch.device("cpu")
    model.to(device)

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n=== Classification Report ===")
    print(
        classification_report(
            all_labels, all_preds, target_names=["Anti", "Neutral", "Pro"]
        )
    )

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
