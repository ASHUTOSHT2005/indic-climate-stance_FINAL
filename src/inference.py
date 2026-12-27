"""CPU inference for the public three-class XLM-R checkpoint."""

import os
import re
from pathlib import Path

REPO = "Ashutosht376/stance-classifier-balanced"
REVISION = "fc77f49e7cb36dcfbdff3b37f2a25a0df3f53169"
FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "label_mapping.json",
]


def model_path():
    if os.getenv("MODEL_DIR"):
        return Path(os.environ["MODEL_DIR"])
    from huggingface_hub import snapshot_download

    repo = os.getenv("MODEL_REPO_ID", REPO)
    revision = os.getenv("MODEL_REVISION", REVISION if repo == REPO else "")
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Set MODEL_REVISION to the model commit SHA")
    return Path(snapshot_download(repo, revision=revision, allow_patterns=FILES))


class Classifier:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = model_path()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model, info = AutoModelForSequenceClassification.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            output_loading_info=True,
            dtype=torch.float32,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("Incomplete checkpoint")
        self.model.eval()
        self.labels = [
            self.model.config.id2label[i].title()
            for i in range(self.model.config.num_labels)
        ]
        if sorted(self.labels) != ["Anti", "Neutral", "Pro"]:
            raise ValueError("Expected Anti, Neutral and Pro labels")

    def __call__(self, texts):
        import torch

        rows = []
        with torch.inference_mode():
            for start in range(0, len(texts), 8):
                batch = self.tokenizer(
                    texts[start : start + 8],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                scores = self.model(**batch).logits.softmax(dim=-1)
                for values in scores.tolist():
                    probs = dict(zip(self.labels, values, strict=True))
                    label = max(probs, key=probs.get)
                    rows.append(
                        {
                            "label": label,
                            "confidence": probs[label],
                            "probabilities": probs,
                        }
                    )
        return rows
