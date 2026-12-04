"""Model comparison, validation selection, and single-run untouched test evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.label_mapping import CANONICAL_LABELS, ID2LABEL, LABEL2ID, map_label
from src.utils.logging_config import load_config, resolve_path, setup_logging
from src.utils.metrics import CANONICAL_CLASSES, compute_classification_metrics

logger = setup_logging("evaluate", "data/manifests/model_evaluation.log")


def evaluate_model_on_csv(
    model_dir: Path,
    csv_path: Path,
    max_length: int = 128,
    batch_size: int = 32,
) -> Dict[str, object]:
    """Run inference on a labeled CSV and compute full classification metrics."""
    df = pd.read_csv(csv_path, keep_default_na=False)
    df = df[df["stance"].isin(LABEL2ID.keys())].copy().reset_index(drop=True)
    y_true = df["stance"].map(LABEL2ID).tolist()
    texts = df["text"].astype(str).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    # Align logits order with canonical LABEL2ID regardless of model config label order
    cfg_id2label = getattr(model.config, "id2label", None) or ID2LABEL
    idx_map: Dict[int, int] = {}
    for model_idx, lbl_name in cfg_id2label.items():
        canon = map_label(lbl_name) or str(lbl_name).upper()
        idx_map[int(model_idx)] = LABEL2ID[canon]

    y_pred: List[int] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            raw_preds = torch.argmax(logits, dim=-1).cpu().tolist()
            y_pred.extend(idx_map[p] for p in raw_preds)

    metrics = compute_classification_metrics(y_true, y_pred, label_names=CANONICAL_CLASSES)
    metrics["samples"] = int(len(df))
    return metrics


def _plot_confusion_matrix(cm: List[List[int]], title: str, out_path: Path) -> None:
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(CANONICAL_CLASSES)))
    ax.set_yticks(range(len(CANONICAL_CLASSES)))
    ax.set_xticklabels(CANONICAL_CLASSES)
    ax.set_yticklabels(CANONICAL_CLASSES)
    ax.set_xlabel("Predicted Stance")
    ax.set_ylabel("True Stance")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                f"{arr[i, j]}",
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_curves(model_dirs: List[Tuple[str, Path]], out_dir: Path) -> None:
    """Plot training/validation loss and validation accuracy/Macro-F1 across models."""
    fig_loss, ax_loss = plt.subplots(figsize=(8.5, 5))
    fig_acc, ax_acc = plt.subplots(figsize=(8.5, 5))
    plotted_loss = False
    plotted_acc = False

    for label, mdir in model_dirs:
        hist_path = mdir / "training_history.json"
        if not hist_path.exists():
            continue
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)

        tr_epochs, tr_losses = [], []
        ev_epochs, ev_losses, ev_accs = [], [], []
        for entry in hist:
            if "loss" in entry and "epoch" in entry:
                tr_epochs.append(entry["epoch"])
                tr_losses.append(entry["loss"])
            if "eval_loss" in entry and "epoch" in entry:
                ev_epochs.append(entry["epoch"])
                ev_losses.append(entry["eval_loss"])
                if "eval_accuracy" in entry:
                    ev_accs.append(entry["eval_accuracy"])

        if tr_epochs:
            ax_loss.plot(tr_epochs, tr_losses, linestyle="--", marker=".", label=f"{label} (train)")
            plotted_loss = True
        if ev_epochs:
            ax_loss.plot(ev_epochs, ev_losses, linestyle="-", marker="o", label=f"{label} (val)")
            plotted_loss = True
        if ev_epochs and ev_accs:
            ax_acc.plot(ev_epochs, ev_accs, marker="o", label=f"{label} (val acc)")
            plotted_acc = True

    if plotted_loss:
        ax_loss.set_title("Training & Validation Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.legend(fontsize=8)
        fig_loss.tight_layout()
        fig_loss.savefig(out_dir / "training_validation_loss.png", dpi=150)
    plt.close(fig_loss)

    if plotted_acc:
        ax_acc.set_title("Validation Accuracy Across Epochs")
        ax_acc.set_xlabel("Epoch")
        ax_acc.set_ylabel("Accuracy")
        ax_acc.legend(fontsize=8)
        fig_acc.tight_layout()
        fig_acc.savefig(out_dir / "training_validation_accuracy.png", dpi=150)
    plt.close(fig_acc)


def run_full_evaluation(
    config_path: str | None = None,
    promote_best: bool = True,
) -> Dict[str, object]:
    """
    Evaluate all trained experiment models on validation set, pick best by validation Macro F1,
    and evaluate the selected best model ONCE on the untouched test set + official gold test set.
    """
    cfg = load_config(config_path)
    eval_dir = resolve_path(cfg["paths"]["model_evaluation_dir"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    models_root = resolve_path(cfg["paths"]["models_dir"]) / "experiments"

    val_csv = resolve_path(cfg["paths"]["hindi_val_csv"])
    test_csv = resolve_path(cfg["paths"]["hindi_test_csv"])
    gold_csv = resolve_path(cfg["paths"]["hindi_gold_test_csv"])
    max_len = int(cfg["training"]["max_length"])

    discovered: List[Tuple[str, str, Path]] = []
    if models_root.exists():
        for exp_dir in sorted(models_root.iterdir()):
            if not exp_dir.is_dir():
                continue
            for mdir in sorted(exp_dir.iterdir()):
                if mdir.is_dir() and (mdir / "config.json").exists():
                    discovered.append((exp_dir.name, mdir.name, mdir))

    if not discovered:
        raise FileNotFoundError(f"No trained models found under {models_root}")

    rows = []
    val_reports: Dict[str, Dict[str, object]] = {}
    curve_inputs: List[Tuple[str, Path]] = []

    for exp_name, model_key, mdir in discovered:
        tag = f"{exp_name}/{model_key}"
        curve_inputs.append((tag, mdir))
        logger.info("Evaluating %s on validation set (%s)", tag, val_csv)
        metrics = evaluate_model_on_csv(mdir, val_csv, max_length=max_len)
        val_reports[tag] = metrics

        summary_file = mdir / "training_summary.json"
        train_meta = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}

        rows.append(
            {
                "experiment": exp_name,
                "model_key": model_key,
                "model_name": train_meta.get("model_name", model_key),
                "train_samples": train_meta.get("train_samples", ""),
                "val_samples": metrics["samples"],
                "val_accuracy": round(metrics["accuracy"], 4),
                "val_precision_macro": round(metrics["precision_macro"], 4),
                "val_recall_macro": round(metrics["recall_macro"], 4),
                "val_macro_f1": round(metrics["macro_f1"], 4),
                "val_weighted_f1": round(metrics["weighted_f1"], 4),
                "f1_PRO": round(metrics["per_class"]["PRO"]["f1"], 4),
                "f1_ANTI": round(metrics["per_class"]["ANTI"]["f1"], 4),
                "f1_NEUTRAL": round(metrics["per_class"]["NEUTRAL"]["f1"], 4),
                "model_dir": str(mdir),
            }
        )

        _plot_confusion_matrix(
            metrics["confusion_matrix"],
            f"Validation Confusion Matrix: {tag}",
            eval_dir / f"confusion_matrix_{exp_name}_{model_key}.png",
        )

    comp_df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    comp_df.to_csv(eval_dir / "model_comparison.csv", index=False)

    # Save markdown comparison table
    md_cols = [
        "experiment", "model_key", "model_name", "train_samples",
        "val_accuracy", "val_macro_f1", "val_weighted_f1",
        "f1_PRO", "f1_ANTI", "f1_NEUTRAL",
    ]
    md_lines = [
        "# Model Comparison (Validation Set)",
        "",
        "| " + " | ".join(md_cols) + " |",
        "| " + " | ".join(["---"] * len(md_cols)) + " |",
    ]
    for _, r in comp_df.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in md_cols) + " |")
    (eval_dir / "model_comparison.md").write_text("\n".join(md_lines), encoding="utf-8")

    _plot_training_curves(curve_inputs, eval_dir)

    # Select best model strictly by validation Macro F1
    best_row = comp_df.iloc[0]
    best_tag = f"{best_row['experiment']}/{best_row['model_key']}"
    best_dir = Path(best_row["model_dir"])
    logger.info("Best model selected by validation Macro F1: %s (%.4f)", best_tag, best_row["val_macro_f1"])

    # Evaluate selected best model ONCE on untouched test split
    test_metrics = evaluate_model_on_csv(best_dir, test_csv, max_length=max_len)
    _plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        f"Untouched Test Confusion Matrix: {best_tag}",
        eval_dir / "best_model_test_confusion_matrix.png",
    )

    # Also evaluate selected model on official handcrafted Hindi gold test set
    gold_metrics = evaluate_model_on_csv(best_dir, gold_csv, max_length=max_len) if gold_csv.exists() else {}
    if gold_metrics:
        _plot_confusion_matrix(
            gold_metrics["confusion_matrix"],
            f"Official Gold Test Confusion Matrix: {best_tag}",
            eval_dir / "best_model_gold_test_confusion_matrix.png",
        )

    # Write combined classification reports
    report_txt = [
        f"SELECTED BEST MODEL (by Validation Macro F1): {best_tag} ({best_row['model_name']})",
        "",
        "=== Validation Classification Reports ===",
    ]
    for tag, rep in val_reports.items():
        report_txt.append(f"\n--- {tag} (macro_f1={rep['macro_f1']:.4f}, acc={rep['accuracy']:.4f}) ---")
        report_txt.append(str(rep["classification_report"]))

    report_txt.append("\n=== Untouched Test Set Evaluation (Selected Best Model Only) ===")
    report_txt.append(f"Model: {best_tag} | Samples: {test_metrics['samples']}")
    report_txt.append(f"Accuracy: {test_metrics['accuracy']:.4f} | Macro F1: {test_metrics['macro_f1']:.4f} | Weighted F1: {test_metrics['weighted_f1']:.4f}")
    report_txt.append(str(test_metrics["classification_report"]))

    if gold_metrics:
        report_txt.append("\n=== Official Handcrafted Hindi Gold Test Set Evaluation ===")
        report_txt.append(f"Model: {best_tag} | Samples: {gold_metrics['samples']}")
        report_txt.append(f"Accuracy: {gold_metrics['accuracy']:.4f} | Macro F1: {gold_metrics['macro_f1']:.4f} | Weighted F1: {gold_metrics['weighted_f1']:.4f}")
        report_txt.append(str(gold_metrics["classification_report"]))

    (eval_dir / "classification_reports.txt").write_text("\n".join(report_txt), encoding="utf-8")

    final_payload = {
        "best_model_tag": best_tag,
        "best_model_name": str(best_row["model_name"]),
        "best_model_dir": str(best_dir),
        "selection_criterion": "validation_macro_f1",
        "validation_comparison": rows,
        "untouched_test_evaluation": test_metrics,
        "official_gold_test_evaluation": gold_metrics,
    }
    with open(eval_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    if promote_best:
        active_dir = resolve_path(cfg["inference"]["active_model_dir"])
        if active_dir.exists():
            shutil.rmtree(active_dir)
        shutil.copytree(best_dir, active_dir)
        logger.info("Promoted best model %s -> %s", best_dir, active_dir)

    return final_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models and test the best model once.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--no_promote", action="store_true", help="Do not copy best model to active_model_dir")
    args = parser.parse_args()
    res = run_full_evaluation(config_path=args.config, promote_best=not args.no_promote)
    print(
        json.dumps(
            {
                "best_model": res["best_model_tag"],
                "untouched_test_accuracy": res["untouched_test_evaluation"]["accuracy"],
                "untouched_test_macro_f1": res["untouched_test_evaluation"]["macro_f1"],
                "gold_test_macro_f1": res["official_gold_test_evaluation"].get("macro_f1"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
