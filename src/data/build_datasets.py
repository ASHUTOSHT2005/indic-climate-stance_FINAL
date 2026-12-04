"""End-to-end data pipeline builder producing normalized datasets and leakage-free splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd

from src.data.dataset_validation import (
    REQUIRED_UNIFIED_FIELDS,
    check_cross_split_leakage,
    remove_near_duplicates_against_eval,
    stratified_group_split,
    validate_unified_dataframe,
)
from src.data.load_gwstance import load_gwstance
from src.data.load_indic import UNIFIED_COLUMNS, load_all_indic_records, load_hindi_indic_climate_stance
from src.data.preprocess import exact_dedup_key
from src.data.translate_gwstance import translate_gwstance_to_hindi
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("build_datasets", "data/manifests/build_datasets.log")


def build_all_datasets(
    config_path: str | None = None,
    translate_gw: bool = True,
    max_gw_translate: int | None = None,
) -> Dict[str, object]:
    """Run Phase 3 integration: load, normalize, deduplicate, split 70/15/15, translate GWStance, and validate."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    split_cfg = cfg["splitting"]

    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & normalize Hindi Indic Climate Stance (preserving official gold test untouched)
    hindi_pool_df, gold_test_df, indic_stats = load_hindi_indic_climate_stance(config_path)
    validate_unified_dataframe(hindi_pool_df, expected_languages={"hi"}, require_no_duplicates=True)
    validate_unified_dataframe(gold_test_df, expected_languages={"hi"}, require_no_duplicates=True)

    # 2. Load & normalize GWStance (English, sentence-level)
    gw_df, gw_stats = load_gwstance(config_path)
    gw_csv = resolve_path(cfg["paths"]["gwstance_processed_csv"])
    gw_df.to_csv(gw_csv, index=False, encoding="utf-8")
    validate_unified_dataframe(gw_df, expected_languages={"en"}, require_no_duplicates=True)

    # 3. Leakage-free 70/15/15 stratified group split on Hindi Indic Climate Stance pool
    train_df, val_df, test_df = stratified_group_split(
        hindi_pool_df,
        group_col="group_id",
        label_col="stance",
        train_ratio=float(split_cfg["train_ratio"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=seed,
    )

    near_thresh = float(split_cfg["near_dup_jaccard_threshold"])
    train_df, near_dups_removed = remove_near_duplicates_against_eval(
        train_df, [val_df, test_df, gold_test_df], near_dup_threshold=near_thresh
    )

    leakage_report = check_cross_split_leakage(
        train_df,
        val_df,
        test_df,
        gold_test_df=gold_test_df,
        near_dup_threshold=near_thresh,
    )
    if leakage_report["exact_text_overlap"] > 0 or leakage_report["group_id_overlap"] > 0 or leakage_report["train_vs_eval_near_dups"] > 0:
        raise RuntimeError(f"Leakage detected across splits: {leakage_report}")

    # Annotate split column in unified hindi_climate_stance.csv (preserving gold_test in separate file + tagged)
    train_s = train_df.assign(split="train")
    val_s = val_df.assign(split="validation")
    test_s = test_df.assign(split="test")
    gold_s = gold_test_df.assign(split="official_gold_test")
    full_hindi_df = pd.concat([train_s, val_s, test_s, gold_s], ignore_index=True)

    hindi_csv = resolve_path(cfg["paths"]["hindi_processed_csv"])
    train_csv = resolve_path(cfg["paths"]["hindi_train_csv"])
    val_csv = resolve_path(cfg["paths"]["hindi_val_csv"])
    test_csv = resolve_path(cfg["paths"]["hindi_test_csv"])
    gold_csv = resolve_path(cfg["paths"]["hindi_gold_test_csv"])

    full_hindi_df.to_csv(hindi_csv, index=False, encoding="utf-8")
    train_df.to_csv(train_csv, index=False, encoding="utf-8")
    val_df.to_csv(val_csv, index=False, encoding="utf-8")
    test_df.to_csv(test_csv, index=False, encoding="utf-8")
    gold_test_df.to_csv(gold_csv, index=False, encoding="utf-8")

    # 4. Translate non-overlapping, non-held-out GWStance sentences for Experiment B
    all_indic = load_all_indic_records(config_path)
    indic_en_all = set()
    for split_df in all_indic.values():
        indic_en_all |= set(split_df["text_en"].astype(str).str.strip())
        indic_en_all |= set(split_df[split_df["language"] == "en"]["text_original"].astype(str).str.strip())
    indic_en_all.discard("")

    eval_hindi_keys = set(val_df["text"].map(exact_dedup_key)) | set(test_df["text"].map(exact_dedup_key)) | set(
        gold_test_df["text"].map(exact_dedup_key)
    )
    train_hindi_keys = set(train_df["text"].map(exact_dedup_key))
    excluded_hi_keys = eval_hindi_keys | train_hindi_keys

    translation_manifest: Dict[str, object] = {"skipped": True}
    translated_gw_df = pd.DataFrame()
    if translate_gw:
        translated_gw_df, translation_manifest = translate_gwstance_to_hindi(
            gwstance_df=gw_df,
            excluded_english_texts=indic_en_all,
            excluded_hindi_keys=excluded_hi_keys,
            config_path=config_path,
            max_samples=max_gw_translate,
        )

    # 5. Build combined_training.csv (Experiment B training data: train_df + validated translated GWStance)
    if len(translated_gw_df) > 0:
        common_cols = [c for c in UNIFIED_COLUMNS if c in train_df.columns and c in translated_gw_df.columns]
        combined_train_df = pd.concat(
            [train_df[common_cols], translated_gw_df[common_cols]],
            ignore_index=True,
        )
    else:
        combined_train_df = train_df.copy()

    # Final safety check: zero overlap between combined_training and val/test/gold_test
    combined_train_df, combined_near_removed = remove_near_duplicates_against_eval(
        combined_train_df, [val_df, test_df, gold_test_df], near_dup_threshold=near_thresh
    )
    combined_leakage = check_cross_split_leakage(
        combined_train_df,
        val_df,
        test_df,
        gold_test_df=gold_test_df,
        near_dup_threshold=near_thresh,
    )
    if combined_leakage["exact_text_overlap"] > 0 or combined_leakage["train_vs_eval_near_dups"] > 0:
        raise RuntimeError(f"Leakage in combined_training.csv: {combined_leakage}")

    combined_csv = resolve_path(cfg["paths"]["combined_training_csv"])
    combined_train_df.to_csv(combined_csv, index=False, encoding="utf-8")

    manifest = {
        "indic_stats": indic_stats,
        "gwstance_stats": gw_stats,
        "splits": {
            "train": {"rows": len(train_df), "stance": train_df["stance"].value_counts().to_dict()},
            "validation": {"rows": len(val_df), "stance": val_df["stance"].value_counts().to_dict()},
            "test": {"rows": len(test_df), "stance": test_df["stance"].value_counts().to_dict()},
            "official_gold_test": {"rows": len(gold_test_df), "stance": gold_test_df["stance"].value_counts().to_dict()},
            "combined_training_exp_b": {
                "rows": len(combined_train_df),
                "stance": combined_train_df["stance"].value_counts().to_dict(),
            },
        },
        "leakage_check_exp_a": leakage_report,
        "leakage_check_exp_b": combined_leakage,
        "gwstance_translation": translation_manifest,
    }

    manifest_path = resolve_path("data/manifests/integrated_dataset_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Integrated data pipeline build complete. Manifest saved to %s", manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build integrated Hindi climate stance datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--skip_translate", action="store_true", help="Skip translating GWStance")
    parser.add_argument("--max_gw_translate", type=int, default=None, help="Optional cap on GWStance translation")
    args = parser.parse_args()

    manifest = build_all_datasets(
        config_path=args.config,
        translate_gw=not args.skip_translate,
        max_gw_translate=args.max_gw_translate,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
