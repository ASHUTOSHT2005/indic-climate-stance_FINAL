#!/usr/bin/env python3
"""
Train and evaluate stance classification models on the integrated Hindi Climate Stance dataset.

Supports three models:
1. AI4Bharat IndicBERT (ai4bharat/IndicBERTv2-MLM-only)
2. Google MuRIL (google/muril-base-cased)
3. XLM-RoBERTa (xlm-roberta-base)

Implements:
- Experiment A: Train on Hindi Indic Climate Stance only
- Experiment B: Train on Hindi + translated GWStance augmentation
- Evaluation on official gold test set (handcrafted, held-out)
- Macro F1 as primary metric for imbalanced classes
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.label_mapping import CANONICAL_LABELS, ID2LABEL, LABEL2ID
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("train_models", "data/manifests/training.log")


# ============================================================================
# Device Selection
# ============================================================================

def select_device(prefer_mps: bool = True) -> tuple[torch.device, str]:
    """Pick the fastest available device. Returns (device, device_name_str)."""
    if prefer_mps and torch.backends.mps.is_available():
        try:
            # Quick sanity check that MPS actually works (some macOS/torch combos crash)
            _ = torch.randn(2, 3, device="mps") @ torch.randn(3, 2, device="mps")
            return torch.device("mps"), "mps"
        except Exception as e:
            logger.warning("MPS sanity check failed (%s); falling back to CPU", e)
    return torch.device("cpu"), "cpu"


# ============================================================================
# Class-Weighted Trainer
# ============================================================================

class WeightedLossTrainer(Trainer):
    """Trainer with class-weighted cross-entropy for imbalanced stance classes."""

    def __init__(self, class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss


def compute_class_weights(labels: List[int], device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights normalized to mean 1."""
    counts = np.bincount(labels, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(counts) * counts)
    weights = weights / weights.mean()
    logger.info("Class weights (ANTI, NEUTRAL, PRO): %s", np.round(weights, 4).tolist())
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ============================================================================
# Dataset Class
# ============================================================================

class StanceDataset(Dataset):
    """PyTorch Dataset for stance classification."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer,
        max_length: int = 128,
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


# ============================================================================
# Metrics
# ============================================================================

def compute_metrics(eval_pred):
    """Compute metrics for evaluation."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average="macro")
    f1_weighted = f1_score(labels, predictions, average="weighted")
    f1_per_class = f1_score(labels, predictions, average=None)

    return {
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "f1_PRO": f1_per_class[2] if len(f1_per_class) > 2 else 0.0,
        "f1_NEUTRAL": f1_per_class[1] if len(f1_per_class) > 1 else 0.0,
        "f1_ANTI": f1_per_class[0] if len(f1_per_class) > 0 else 0.0,
    }


def detailed_evaluation(
    model,
    tokenizer,
    texts: List[str],
    labels: List[int],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = 128,
) -> Dict:
    """Run detailed evaluation with confusion matrix and per-class metrics."""
    model.eval()
    model.to(device)

    dataset = StanceDataset(texts, labels, tokenizer, max_length)
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels_batch.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    f1_per_class = f1_score(all_labels, all_preds, average=None)
    precision_per_class, recall_per_class, _, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, labels=[0, 1, 2]
    )
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2])

    # Per-class metrics
    class_names = ["ANTI", "NEUTRAL", "PRO"]
    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision_per_class[i]) if i < len(precision_per_class) else 0.0,
            "recall": float(recall_per_class[i]) if i < len(recall_per_class) else 0.0,
            "f1": float(f1_per_class[i]) if i < len(f1_per_class) else 0.0,
            "support": int(support[i]) if i < len(support) else 0,
        }

    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            all_labels, all_preds, target_names=class_names, output_dict=True
        ),
    }


# ============================================================================
# Training Function
# ============================================================================

def train_model(
    model_name: str,
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    output_dir: Path,
    max_length: int = 128,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    num_epochs: int = 3,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    early_stopping_patience: int = 2,
    seed: int = 42,
    use_cpu: bool = True,
) -> Tuple[AutoModelForSequenceClassification, AutoTokenizer, Dict]:
    """Train a single model and return model, tokenizer, and eval results."""

    logger.info(f"Loading tokenizer and model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="single_label_classification",
    )

    # Device selection: MPS preferred (fast), CPU fallback (set use_cpu=True to force)
    if use_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = torch.device("cpu")
        device_name = "cpu"
        logger.info("Using CPU for training (MPS disabled by flag)")
    else:
        device, device_name = select_device(prefer_mps=True)
        logger.info("Using device: %s", device_name)
    model.to(device)

    # Create datasets
    train_dataset = StanceDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = StanceDataset(val_texts, val_labels, tokenizer, max_length)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        learning_rate=learning_rate,
        logging_dir=str(output_dir / "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        seed=seed,
        report_to="none",
        dataloader_pin_memory=False,
        use_cpu=(device_name == "cpu"),
        save_total_limit=1,
        save_only_model=True,
    )

    class_weights = compute_class_weights(train_labels, device)

    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )

    logger.info(f"Starting training for {model_name} on {device_name}...")
    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time
    logger.info(f"Training completed in {training_time:.1f}s")

    # Persist training history for plotting (used by src/models/evaluate.py)
    history = []
    for entry in trainer.state.log_history:
        history.append({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in entry.items()})
    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    logger.info("Evaluating on validation set...")
    eval_results = trainer.evaluate()
    logger.info(f"Validation results: {eval_results}")

    # Save model and tokenizer
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Save label mapping
    with open(output_dir / "label_mapping.json", "w") as f:
        json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2)

    # Save training summary (read by evaluate.py for model comparison table)
    summary = {
        "model_name": model_name,
        "device": device_name,
        "train_samples": len(train_texts),
        "val_samples": len(val_texts),
        "class_weights": class_weights.cpu().tolist(),
        "training_time_seconds": round(training_time, 1),
        "num_epochs_configured": num_epochs,
        "final_validation": eval_results,
    }
    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Model saved to {output_dir}")

    return model, tokenizer, eval_results


# ============================================================================
# Data Loading Helpers
# ============================================================================

def load_split_data(config_path: Optional[str], split: str) -> Tuple[List[str], List[int]]:
    """Load texts and labels from a processed CSV split."""
    cfg = load_config(config_path)
    if split == "train":
        csv_path = resolve_path(cfg["paths"]["hindi_train_csv"])
    elif split == "validation":
        csv_path = resolve_path(cfg["paths"]["hindi_val_csv"])
    elif split == "test":
        csv_path = resolve_path(cfg["paths"]["hindi_test_csv"])
    elif split == "gold_test":
        csv_path = resolve_path(cfg["paths"]["hindi_gold_test_csv"])
    elif split == "combined":
        csv_path = resolve_path(cfg["paths"]["combined_training_csv"])
    else:
        raise ValueError(f"Unknown split: {split}")

    df = pd.read_csv(csv_path, keep_default_na=False)
    texts = df["text"].astype(str).tolist()
    labels = df["stance"].map(LABEL2ID).astype(int).tolist()
    logger.info(f"Loaded {split}: {len(texts)} samples, stance dist: {df['stance'].value_counts().to_dict()}")
    return texts, labels


def load_experiment_b_data(config_path: Optional[str]) -> Tuple[List[str], List[int]]:
    """Load combined training data for Experiment B (Hindi + translated GWStance)."""
    return load_split_data(config_path, "combined")


# ============================================================================
# Main Training Pipeline
# ============================================================================

def run_experiment(
    experiment_name: str,
    model_key: str,
    model_name: str,
    train_texts: List[str],
    train_labels: List[int],
    val_texts: List[str],
    val_labels: List[int],
    test_texts: List[str],
    test_labels: List[int],
    gold_test_texts: List[str],
    gold_test_labels: List[int],
    config,
    base_output_dir: Path,
    use_cpu: bool = True,
) -> Dict:
    """Run a complete experiment: train, validate, test on test + gold test."""

    output_dir = base_output_dir / experiment_name / model_key
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"Experiment: {experiment_name} | Model: {model_key} ({model_name})")
    logger.info(f"{'='*60}")

    # Train
    model, tokenizer, val_results = train_model(
        model_name=model_name,
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        output_dir=output_dir,
        max_length=config["training"]["max_length"],
        batch_size=config["training"]["batch_size"],
        learning_rate=config["training"]["learning_rate"],
        num_epochs=config["training"]["num_epochs"],
        weight_decay=config["training"]["weight_decay"],
        warmup_ratio=config["training"]["warmup_ratio"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
        seed=config["project"]["seed"],
        use_cpu=use_cpu,
    )

    # Evaluate on standard test set
    device, _ = select_device(prefer_mps=not use_cpu)
    logger.info("Evaluating on standard test set...")
    test_results = detailed_evaluation(
        model, tokenizer, test_texts, test_labels, device,
        batch_size=config["training"]["batch_size"],
        max_length=config["training"]["max_length"],
    )

    # Evaluate on official gold test set (handcrafted, held-out)
    logger.info("Evaluating on OFFICIAL GOLD TEST set...")
    gold_results = detailed_evaluation(
        model, tokenizer, gold_test_texts, gold_test_labels, device,
        batch_size=config["training"]["batch_size"],
        max_length=config["training"]["max_length"],
    )

    # Save all results
    results = {
        "experiment": experiment_name,
        "model": model_key,
        "model_name": model_name,
        "validation": val_results,
        "test": test_results,
        "gold_test": gold_results,
    }

    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved to {results_path}")

    # Print summary
    logger.info(f"\n--- {experiment_name} / {model_key} SUMMARY ---")
    logger.info(f"Val F1 Macro: {val_results.get('eval_f1_macro', 'N/A')}")
    logger.info(f"Test F1 Macro: {test_results['f1_macro']:.4f}")
    logger.info(f"Gold Test F1 Macro: {gold_results['f1_macro']:.4f}")
    logger.info(f"Gold Test Accuracy: {gold_results['accuracy']:.4f}")
    logger.info(f"Gold Test Per-Class F1: { {k: v['f1'] for k, v in gold_results['per_class'].items()} }")
    logger.info(f"Gold Test Confusion Matrix:\n{np.array(gold_results['confusion_matrix'])}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Train stance classification models on integrated datasets.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config.yaml")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["indicbert", "muril", "xlmr"],
                        choices=["indicbert", "muril", "xlmr"],
                        help="Models to train")
    parser.add_argument("--experiments", type=str, nargs="+",
                        default=["exp_a", "exp_b"],
                        choices=["exp_a", "exp_b"],
                        help="Experiments to run")
    parser.add_argument("--use_cpu", action="store_true", default=False,
                        help="Force CPU training (default: auto-select MPS, fall back to CPU)")
    parser.add_argument("--skip_training", action="store_true", help="Only evaluate existing models")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    set_seed(config["project"]["seed"])

    # Models are saved under models/experiments/<experiment>/<model_key> so that
    # src/models/evaluate.py discovers them automatically.
    base_output_dir = resolve_path(config["paths"]["models_dir"]) / "experiments"
    base_output_dir.mkdir(parents=True, exist_ok=True)

    # Model configurations
    model_configs = {
        "indicbert": config["training"]["models"]["indicbert"],
        "muril": config["training"]["models"]["muril"],
        "xlmr": config["training"]["models"]["xlmr"],
    }

    # Load data for Experiment A (Hindi Indic Climate Stance only)
    train_texts_a, train_labels_a = load_split_data(args.config, "train")
    val_texts_a, val_labels_a = load_split_data(args.config, "validation")
    test_texts_a, test_labels_a = load_split_data(args.config, "test")
    gold_texts_a, gold_labels_a = load_split_data(args.config, "gold_test")

    # Load data for Experiment B (with GWStance augmentation)
    if "exp_b" in args.experiments:
        train_texts_b, train_labels_b = load_experiment_b_data(args.config)
        logger.info(f"Experiment B training data: {len(train_texts_b)} samples")
    else:
        train_texts_b, train_labels_b = train_texts_a, train_labels_a

    # Run experiments
    all_results = {}

    for exp_name in args.experiments:
        if exp_name == "exp_a":
            train_t, train_l = train_texts_a, train_labels_a
        else:
            train_t, train_l = train_texts_b, train_labels_b

        for model_key in args.models:
            model_name = model_configs[model_key]

            if args.skip_training:
                # Load existing model and evaluate only
                model_dir = base_output_dir / exp_name / model_key
                if not model_dir.exists():
                    logger.warning(f"Model not found at {model_dir}, skipping")
                    continue
                logger.info(f"Loading existing model from {model_dir}")
                tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
                model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
                device, _ = select_device(prefer_mps=not args.use_cpu)
                model.to(device)

                test_results = detailed_evaluation(
                    model, tokenizer, test_texts_a, test_labels_a, device,
                    batch_size=config["training"]["batch_size"],
                    max_length=config["training"]["max_length"],
                )
                gold_results = detailed_evaluation(
                    model, tokenizer, gold_texts_a, gold_labels_a, device,
                    batch_size=config["training"]["batch_size"],
                    max_length=config["training"]["max_length"],
                )
                results = {
                    "experiment": exp_name,
                    "model": model_key,
                    "model_name": model_name,
                    "test": test_results,
                    "gold_test": gold_results,
                }
            else:
                results = run_experiment(
                    experiment_name=exp_name,
                    model_key=model_key,
                    model_name=model_name,
                    train_texts=train_t,
                    train_labels=train_l,
                    val_texts=val_texts_a,
                    val_labels=val_labels_a,
                    test_texts=test_texts_a,
                    test_labels=test_labels_a,
                    gold_test_texts=gold_texts_a,
                    gold_test_labels=gold_labels_a,
                    config=config,
                    base_output_dir=base_output_dir,
                    use_cpu=args.use_cpu,
                )

            all_results[f"{exp_name}_{model_key}"] = results

    # Save aggregate results
    agg_path = base_output_dir / "all_experiments_results.json"
    with open(agg_path, "w") as f:
        # Convert numpy types to native Python for JSON serialization
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        json.dump(convert(all_results), f, indent=2, ensure_ascii=False)
    logger.info(f"\nAll experiment results saved to {agg_path}")

    # Print comparison table
    print("\n" + "=" * 100)
    print("MODEL COMPARISON (Gold Test Set - Official Handcrafted Held-Out)")
    print("=" * 100)
    print(f"{'Experiment':<12} {'Model':<10} {'Accuracy':>10} {'F1 Macro':>10} {'F1 Weighted':>12} {'F1 PRO':>8} {'F1 NEU':>8} {'F1 ANTI':>8}")
    print("-" * 100)

    best_f1 = -1
    best_key = None
    for key, res in all_results.items():
        gold = res.get("gold_test", {})
        acc = gold.get("accuracy", 0)
        f1_macro = gold.get("f1_macro", 0)
        f1_w = gold.get("f1_weighted", 0)
        f1_pro = gold.get("per_class", {}).get("PRO", {}).get("f1", 0)
        f1_neu = gold.get("per_class", {}).get("NEUTRAL", {}).get("f1", 0)
        f1_anti = gold.get("per_class", {}).get("ANTI", {}).get("f1", 0)
        exp, model = key.split("_", 1)
        print(f"{exp:<12} {model:<10} {acc:>10.4f} {f1_macro:>10.4f} {f1_w:>12.4f} {f1_pro:>8.4f} {f1_neu:>8.4f} {f1_anti:>8.4f}")
        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_key = key

    print("-" * 100)
    if best_key:
        print(f"BEST MODEL: {best_key} (Gold Test Macro F1: {best_f1:.4f})")

    logger.info("Training and evaluation complete!")


if __name__ == "__main__":
    main()