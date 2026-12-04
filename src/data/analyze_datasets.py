"""Comprehensive EDA and visualization generator for Indic Climate Stance and GWStance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data.load_gwstance import load_gwstance
from src.data.load_indic import load_all_indic_records
from src.data.preprocess import exact_dedup_key
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("analyze_datasets", "data/manifests/dataset_analysis.log")


def _load_existing_hindi_legacy(cfg: dict) -> pd.DataFrame:
    legacy_path = resolve_path("data/processed/hindi_stance_weakly_supervised.csv")
    if not legacy_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(legacy_path, keep_default_na=False)
    out = pd.DataFrame(
        {
            "id": df["id"],
            "text": df["clean_text"],
            "text_original": df["raw_text"],
            "language": df["language"],
            "stance": df["label"].str.upper(),
            "original_label": df["label"],
            "dataset_source": "existing_weak_hindi",
            "article_id": df["id"],
            "group_id": df["duplicate_group"].replace("", pd.NA).fillna(df["id"]),
            "annotation_level": "article",
            "translation_status": "original_hi",
            "script": "devanagari",
        }
    )
    return out


def generate_dataset_analysis(config_path: str | None = None) -> Dict[str, object]:
    """Compute all required dataset statistics and generate 5 visualizations."""
    cfg = load_config(config_path)
    out_dir = resolve_path(cfg["paths"]["dataset_analysis_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Indic Climate Stance (all languages + splits)
    indic_splits = load_all_indic_records(config_path)
    indic_all = pd.concat(list(indic_splits.values()), ignore_index=True)

    # 2. Load GWStance (annotated sentences)
    gw_df, gw_stats = load_gwstance(config_path)

    # 3. Load existing project weak Hindi dataset (for full project context)
    legacy_df = _load_existing_hindi_legacy(cfg)

    # Combine new integrated datasets (Indic Climate Stance + GWStance)
    integrated_cols = [
        "id", "text", "text_original", "language", "stance", "original_label",
        "dataset_source", "article_id", "group_id", "annotation_level", "translation_status",
    ]
    combined = pd.concat(
        [indic_all[integrated_cols], gw_df[integrated_cols]],
        ignore_index=True,
    )

    # Cross-dataset overlap check (GWStance English vs Indic Climate Stance text_en)
    ics_en_texts = set(indic_all[indic_all["language"] == "en"]["text_original"].str.strip()) | set(
        indic_all["text_en"].astype(str).str.strip()
    )
    ics_en_texts.discard("")
    gw_overlap_count = int(gw_df["text_original"].str.strip().isin(ics_en_texts).sum())

    # Required 12 statistics
    lang_counts = combined["language"].value_counts().to_dict()
    stance_counts = combined["stance"].value_counts().to_dict()

    # Raw missing values check across raw files
    raw_indic_train = pd.read_csv(
        resolve_path(cfg["paths"]["indic_raw_dir"]) / cfg["datasets"]["indic_climate_stance"]["train_file"],
        keep_default_na=False,
    )
    raw_gwsd = pd.read_csv(
        resolve_path(cfg["paths"]["gwstance_raw_dir"]) / cfg["datasets"]["gwstance"]["gwsd_file"],
        sep="\t",
        keep_default_na=False,
    )

    missing_stats = {
        "indic_train_empty_text": int((raw_indic_train["text"].astype(str).str.strip() == "").sum()),
        "indic_train_empty_label": int((raw_indic_train["label"].astype(str).str.strip() == "").sum()),
        "gwstance_empty_sentence": int((raw_gwsd["sentence"].astype(str).str.strip() == "").sum()),
        "gwstance_empty_bayesian_probs_screening": int((raw_gwsd["agree"].astype(str).str.strip() == "").sum()),
    }

    dup_stats = {
        "indic_all_exact_text_dups": int(indic_all["text"].map(exact_dedup_key).duplicated().sum()),
        "indic_hindi_exact_text_dups": int(
            indic_all[indic_all["language"] == "hi"]["text"].map(exact_dedup_key).duplicated().sum()
        ),
        "gwstance_screening_repeats": int(gw_stats["gwstance_screening_rows_excluded"]),
        "gwstance_annotated_exact_dups": int(gw_stats["gwstance_exact_duplicates_removed"]),
        "gwstance_already_in_indic_climate_stance_en": gw_overlap_count,
    }

    dataset_wise_stance = (
        combined.groupby(["dataset_source", "stance"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    hindi_indic = indic_all[indic_all["language"] == "hi"]
    hindi_split_stance = (
        hindi_indic.groupby(["orig_split", "stance"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    hindi_script_counts = hindi_indic["script"].value_counts().to_dict()
    translation_dist = combined["translation_status"].value_counts().to_dict()
    annotation_level_dist = combined["annotation_level"].value_counts().to_dict()

    # Include legacy existing dataset stats in separate section
    legacy_stats = {
        "rows": int(len(legacy_df)),
        "stance_distribution": legacy_df["stance"].value_counts().to_dict() if len(legacy_df) else {},
        "annotation_level": "article (weakly supervised)" if len(legacy_df) else "none",
    }

    summary = {
        "total_records_integrated_raw_normalized": int(len(combined)),
        "indic_climate_stance_total": int(len(indic_all)),
        "gwstance_unique_annotated_sentences": int(len(gw_df)),
        "gwstance_raw_stats": gw_stats,
        "language_counts": {
            "hi": int(lang_counts.get("hi", 0)),
            "en": int(lang_counts.get("en", 0)),
            "bn": int(lang_counts.get("bn", 0)),
        },
        "stance_counts": {
            "PRO": int(stance_counts.get("PRO", 0)),
            "ANTI": int(stance_counts.get("ANTI", 0)),
            "NEUTRAL": int(stance_counts.get("NEUTRAL", 0)),
        },
        "missing_value_statistics": missing_stats,
        "duplicate_statistics": dup_stats,
        "dataset_wise_class_distribution": dataset_wise_stance,
        "indic_hindi_split_class_distribution": hindi_split_stance,
        "indic_hindi_script_distribution": hindi_script_counts,
        "original_vs_translated_distribution": translation_dist,
        "annotation_level_distribution": annotation_level_dist,
        "existing_legacy_hindi_dataset": legacy_stats,
    }

    with open(out_dir / "dataset_analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # --- Visualizations ---
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "ggplot")

    # 1. Class distribution bar chart (Integrated Hindi vs GWStance)
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["PRO", "ANTI", "NEUTRAL"]
    colors = ["#22c55e", "#ef4444", "#f59e0b"]
    vals = [summary["stance_counts"][k] for k in order]
    bars = ax.bar(order, vals, color=colors, edgecolor="#1e293b")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.015, f"{v:,}", ha="center", fontweight="bold")
    ax.set_title("Overall Class Distribution (Indic Climate Stance + GWStance)")
    ax.set_ylabel("Number of Samples")
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Dataset distribution chart
    fig, ax = plt.subplots(figsize=(9, 5))
    ds_counts = pd.Series(
        {
            "Indic CS (Hindi)": int((indic_all["language"] == "hi").sum()),
            "Indic CS (Bengali)": int((indic_all["language"] == "bn").sum()),
            "Indic CS (English)": int((indic_all["language"] == "en").sum()),
            "GWStance (English)": int(len(gw_df)),
            "Existing Weak Hindi": int(len(legacy_df)),
        }
    )
    bars = ax.bar(ds_counts.index, ds_counts.values, color="#0ea5e9", edgecolor="#1e293b")
    for bar, v in zip(bars, ds_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(ds_counts.values) * 0.015, f"{v:,}", ha="center", fontweight="bold")
    ax.set_title("Dataset Size Distribution Across Sources")
    ax.set_ylabel("Records")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Language distribution chart
    fig, ax = plt.subplots(figsize=(7, 5))
    langs = ["Hindi (hi)", "Bengali (bn)", "English (en)"]
    lvals = [summary["language_counts"]["hi"], summary["language_counts"]["bn"], summary["language_counts"]["en"]]
    bars = ax.bar(langs, lvals, color=["#6366f1", "#14b8a6", "#f97316"], edgecolor="#1e293b")
    for bar, v in zip(bars, lvals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(lvals) * 0.015, f"{v:,}", ha="center", fontweight="bold")
    ax.set_title("Language Distribution (Indic Climate Stance + GWStance)")
    ax.set_ylabel("Records")
    fig.tight_layout()
    fig.savefig(out_dir / "language_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Sample length distribution (word count)
    fig, ax = plt.subplots(figsize=(9, 5))
    hi_words = hindi_indic["text"].str.split().str.len()
    gw_words = gw_df["text"].str.split().str.len()
    ax.hist(hi_words.clip(upper=100), bins=35, alpha=0.65, label=f"Indic CS Hindi (median={hi_words.median():.0f} words)", color="#6366f1")
    ax.hist(gw_words.clip(upper=100), bins=35, alpha=0.65, label=f"GWStance English (median={gw_words.median():.0f} words)", color="#f97316")
    ax.set_title("Sample Word-Length Distribution (Clipped at 100 words)")
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "sample_length_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Dataset source comparison (PRO / ANTI / NEUTRAL by dataset)
    fig, ax = plt.subplots(figsize=(9, 5))
    comp_df = pd.DataFrame(
        {
            "Indic CS (Hindi)": hindi_indic["stance"].value_counts(),
            "Indic CS (Bengali)": indic_all[indic_all["language"] == "bn"]["stance"].value_counts(),
            "Indic CS (English)": indic_all[indic_all["language"] == "en"]["stance"].value_counts(),
            "GWStance (English)": gw_df["stance"].value_counts(),
        }
    ).fillna(0).reindex(["PRO", "ANTI", "NEUTRAL"])
    comp_df.T.plot(kind="bar", ax=ax, color=["#22c55e", "#ef4444", "#f59e0b"], edgecolor="#1e293b")
    ax.set_title("Class Distribution Comparison Across Dataset Subsets")
    ax.set_ylabel("Number of Samples")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_source_comparison.png", dpi=150)
    plt.close(fig)

    # Markdown analysis report
    report_lines = [
        "# Dataset Analysis Report: Indic Climate Stance & GWStance",
        "",
        "## 1. Overview & Provenance",
        f"- **Total integrated records (Indic Climate Stance all splits + GWStance unique annotated):** {summary['total_records_integrated_raw_normalized']:,}",
        f"- **Indic Climate Stance total (hi + bn + en):** {summary['indic_climate_stance_total']:,}",
        f"- **GWStance unique annotated sentences (`GWSD.tsv` excluding 250 screening rows & 8 exact repeats):** {summary['gwstance_unique_annotated_sentences']:,}",
        f"- **Existing project weakly supervised Hindi dataset (`hindi_stance_weakly_supervised.csv`):** {legacy_stats['rows']:,} records (preserved untouched)",
        "",
        "## 2. Language Counts",
        f"- **Hindi (`hi`):** {summary['language_counts']['hi']:,}",
        f"- **Bengali (`bn`):** {summary['language_counts']['bn']:,}",
        f"- **English (`en`):** {summary['language_counts']['en']:,}",
        "",
        "### Hindi Script Breakdown (Indic Climate Stance)",
    ]
    for k, v in hindi_script_counts.items():
        report_lines.append(f"- `{k}`: {v:,}")

    report_lines.extend(
        [
            "",
            "## 3. Stance Class Distribution (Canonical Mapping)",
            f"- **PRO:** {summary['stance_counts']['PRO']:,}",
            f"- **ANTI:** {summary['stance_counts']['ANTI']:,}",
            f"- **NEUTRAL:** {summary['stance_counts']['NEUTRAL']:,}",
            "",
            "## 4. Missing-Value & Duplicate Statistics",
            "```json",
            json.dumps({"missing": missing_stats, "duplicates": dup_stats}, indent=2),
            "```",
            "",
            "## 5. Dataset-wise Class Distribution",
            "```json",
            json.dumps(dataset_wise_stance, indent=2),
            "```",
            "",
            "## 6. Original vs. Translated Distribution",
            "```json",
            json.dumps(translation_dist, indent=2),
            "```",
            "",
            "## 7. Annotation Granularity Distribution",
            "```json",
            json.dumps(annotation_level_dist, indent=2),
            "```",
            "",
            "## 8. Key Methodological Findings & Limitations",
            "1. **Indic Climate Stance HF URL vs GitHub Repo:** `https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic` hosts the trained ensemble model; the raw/processed splits live in its companion GitHub repository `https://github.com/Aakash25-11-04/Climate_Stance_Indic`.",
            "2. **GWStance Overlap:** Out of 2,042 unique non-screening sentences in `GWSD.tsv`, **"
            f"{gw_overlap_count:,}** are already incorporated in Indic Climate Stance (`source='gwsd'`). Therefore, naive merging would cause massive cross-dataset duplication and train/test leakage.",
            "3. **Annotation Granularity:** Both GWStance (`GWSD.tsv`) and Indic Climate Stance contain sentence/comment/headline-level annotations rather than full multi-sentence news article IDs. Indic Climate Stance provides `group_id` linking translations/transliterations/code-mixed variants of the same item.",
            "4. **Synthetic & Translated Provenance:** Indic Climate Stance Hindi contains machine-translated (NLLB-200), transliterated (Romanized), code-mixed, synthetic/template, and targeted contrast examples alongside handcrafted validation/gold test sets.",
            "5. **Pandas `None` String Hazard:** In Indic Climate Stance, the neutral label string `'None'` must be read with `keep_default_na=False` so pandas does not coerce it to `NaN`.",
        ]
    )
    (out_dir / "dataset_analysis_report.md").write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Saved EDA report and 5 visualizations to %s", out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Indic Climate Stance and GWStance datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()
    summary = generate_dataset_analysis(args.config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
