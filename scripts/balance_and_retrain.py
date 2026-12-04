#!/usr/bin/env python3
"""
Complete script to balance dataset AND retrain model with class weighting.
Run this once to create balanced data and retrain.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# ============================================================
# STEP 1: Create balanced dataset
# ============================================================
print("=" * 60)
print("STEP 1: Creating balanced dataset")
print("=" * 60)

INPUT_PATH = Path("data/processed/combined_training.csv")
BALANCED_PATH = Path("data/processed/combined_training_balanced.csv")

df = pd.read_csv(INPUT_PATH)
print(f"Original: {len(df)} samples")
print(df['stance'].value_counts())

class_counts = df['stance'].value_counts()
min_count = class_counts.min()
print(f"\nMinority class (ANTI): {min_count}")

balanced_dfs = []
for stance in ['PRO', 'NEUTRAL', 'ANTI']:
    class_df = df[df['stance'] == stance]
    if len(class_df) > min_count:
        sampled = class_df.sample(n=min_count, random_state=42)
    else:
        sampled = class_df
    balanced_dfs.append(sampled)
    print(f"  {stance}: {len(class_df)} -> {len(sampled)}")

balanced_df = pd.concat(balanced_dfs, ignore_index=True)
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

BALANCED_PATH.parent.mkdir(parents=True, exist_ok=True)
balanced_df.to_csv(BALANCED_PATH, index=False)
print(f"\nSaved balanced data to: {BALANCED_PATH}")
print(f"Balanced distribution:\n{balanced_df['stance'].value_counts()}")

# ============================================================
# STEP 2: Retrain with balanced data + class weights
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Retraining model")
print("=" * 60)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

LABEL2ID = {'Anti': 0, 'Neutral': 1, 'Pro': 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Map dataset labels to our labels
STANCE_MAP = {'PRO': 'Pro', 'NEUTRAL': 'Neutral', 'ANTI': 'Anti'}

class StanceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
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
            text, truncation=True, max_length=self.max_length,
            padding='max_length', return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    f1_macro = f1_score(labels, preds, average='macro')
    f1_weighted = f1_score(labels, preds, average='weighted')
    acc = (preds == labels).mean()
    return {'accuracy': acc, 'f1_macro': f1_macro, 'f1_weighted': f1_weighted}

# Load balanced data
df = pd.read_csv(BALANCED_PATH)
df['label_mapped'] = df['stance'].map(STANCE_MAP)
df['label_id'] = df['label_mapped'].map(LABEL2ID)

# Split
train_df, val_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df['label_id']
)
print(f"Train: {len(train_df)}, Val: {len(val_df)}")

# Compute class weights
class_weights = compute_class_weight('balanced', classes=np.unique(train_df['label_id']), y=train_df['label_id'])
class_weights = torch.tensor(class_weights, dtype=torch.float)
print(f"Class weights: {class_weights}")

# Custom Trainer with weighted loss
class WeightedTrainer(Trainer):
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

# Setup
model_name = "xlm-roberta-base"
output_dir = "models/stance_classifier_balanced"
max_length = 256

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID,
    problem_type="single_label_classification"
)
device = torch.device("cpu")
model.to(device)

train_dataset = StanceDataset(train_df['text'].tolist(), train_df['label_id'].tolist(), tokenizer, max_length)
val_dataset = StanceDataset(val_df['text'].tolist(), val_df['label_id'].tolist(), tokenizer, max_length)

training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=4,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=100,
    weight_decay=0.01,
    learning_rate=2e-5,
    logging_dir=f'{output_dir}/logs',
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    seed=42,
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

print("Starting training...")
trainer.train()

print("Evaluating...")
results = trainer.evaluate()
print(f"Validation results: {results}")

# Save
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
import json
with open(Path(output_dir) / "label_mapping.json", "w") as f:
    json.dump({"label2id": LABEL2ID, "id2label": ID2LABEL}, f)

print(f"\nModel saved to: {output_dir}")

# Detailed evaluation
from torch.utils.data import DataLoader
val_loader = DataLoader(val_dataset, batch_size=16)
model.eval()
all_preds, all_labels = [], []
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

print("\n✅ Done! Use the new model at: models/stance_classifier_balanced/")