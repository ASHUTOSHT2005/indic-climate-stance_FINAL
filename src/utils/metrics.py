"""Evaluation metrics utilities for three-class climate stance detection."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


CANONICAL_CLASSES = ["ANTI", "NEUTRAL", "PRO"]


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: List[str] | None = None,
) -> Dict[str, object]:
    """Compute accuracy, precision, recall, macro/weighted F1, per-class F1, and confusion matrix."""
    names = label_names or CANONICAL_CLASSES
    labels = list(range(len(names)))

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0))

    per_class_f1_arr = f1_score(y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0)
    per_class_prec_arr = precision_score(y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0)
    per_class_rec_arr = recall_score(y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0)

    per_class = {
        names[i]: {
            "precision": float(per_class_prec_arr[i]),
            "recall": float(per_class_rec_arr[i]),
            "f1": float(per_class_f1_arr[i]),
            "support": int((y_true_arr == i).sum()),
        }
        for i in labels
    }

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()
    report_str = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=names,
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "per_class": per_class,
        "confusion_matrix": cm,
        "classification_report": report_str,
    }
