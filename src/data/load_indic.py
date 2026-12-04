"""Loader and normalizer for the Indic Climate Stance dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import pandas as pd

from src.data.label_mapping import CANONICAL_LABELS, map_label
from src.data.preprocess import detect_script, exact_dedup_key, normalize_devanagari_text
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("load_indic", "data/manifests/load_indic.log")


UNIFIED_COLUMNS = [
    "id",
    "text",
    "text_original",
    "language",
    "stance",
    "original_label",
    "dataset_source",
    "article_id",
    "group_id",
    "annotation_level",
    "translation_status",
    "script",
    "source_subtype",
    "orig_split",
    "text_en",
    "bt_similarity",
]


def _infer_annotation_level(source: str, source_type: str) -> str:
    src = (source or "").strip().lower()
    st = (source_type or "").strip().lower()
    if src == "dhoroni":
        return "headline_or_lead"
    if src == "gwsd":
        return "sentence"
    if st in ("handcrafted", "handcrafted_validation"):
        return "comment"
    if src in ("climatestance", "tweet_eval_climate"):
        return "tweet"
    if src in ("targeted", "template"):
        return "synthetic_comment"
    return "sentence_or_comment"


def _infer_translation_status(source_type: str, language: str) -> str:
    st = (source_type or "").strip().lower()
    if st == "translated":
        return "machine_translated"
    if st in ("transliterated", "targeted_transliterated"):
        return "transliterated"
    if st in ("codemixed", "targeted_codemixed"):
        return "codemixed"
    if st in ("synthetic", "targeted"):
        return "synthetic"
    if st in ("original", "handcrafted", "handcrafted_validation"):
        return f"original_{language}" if language else "original"
    return st or "unknown"


def _normalize_frame(df: pd.DataFrame, split_origin: str) -> pd.DataFrame:
    records = []
    for idx, row in df.iterrows():
        raw_text = str(row.get("text", "") or "")
        lang = str(row.get("language", "") or "").strip().lower()
        orig_label = str(row.get("label", "") or "").strip()
        stance = map_label(orig_label, source="indic_climate_stance")
        if stance not in CANONICAL_LABELS:
            continue

        cleaned = normalize_devanagari_text(raw_text)
        if not cleaned:
            continue

        source_val = str(row.get("source", "") or split_origin).strip()
        source_type = str(row.get("source_type", "") or "").strip()
        script = str(row.get("script", "") or "").strip() or detect_script(cleaned)
        group_id = str(row.get("group_id", "") or "").strip()
        rec_id = str(row.get("id", "") or f"{split_origin}_{idx}").strip()

        records.append(
            {
                "id": rec_id,
                "text": cleaned,
                "text_original": raw_text,
                "language": lang,
                "stance": stance,
                "original_label": orig_label,
                "dataset_source": "indic_climate_stance",
                "article_id": "",  # Indic Climate Stance has group_id (source-item grouping), not article_id
                "group_id": group_id if group_id else rec_id,
                "annotation_level": _infer_annotation_level(source_val, source_type),
                "translation_status": _infer_translation_status(source_type, lang),
                "script": script,
                "source_subtype": source_val,
                "orig_split": split_origin,
                "text_en": str(row.get("text_en", "") or "").strip(),
                "bt_similarity": str(row.get("bt_similarity", "") or "").strip(),
            }
        )
    return pd.DataFrame(records, columns=UNIFIED_COLUMNS)


def load_all_indic_records(config_path: str | None = None) -> Dict[str, pd.DataFrame]:
    """Load all Indic Climate Stance splits (hi, bn, en) using keep_default_na=False."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["indic_raw_dir"])
    ds_cfg = cfg["datasets"]["indic_climate_stance"]

    split_paths = {
        "train": raw_dir / ds_cfg["train_file"],
        "dev": raw_dir / ds_cfg["dev_file"],
        "dev_handcrafted": raw_dir / ds_cfg["dev_handcrafted_file"],
        "gold_test": raw_dir / ds_cfg["gold_test_file"],
        "train_en": raw_dir / ds_cfg["train_en_file"],
    }

    frames: Dict[str, pd.DataFrame] = {}
    for split_name, path in split_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Indic Climate Stance file not found: {path}")
        raw_df = pd.read_csv(path, keep_default_na=False)
        norm_df = _normalize_frame(raw_df, split_origin=split_name)
        frames[split_name] = norm_df
        logger.info("Loaded Indic Climate Stance [%s]: raw=%d normalized=%d", split_name, len(raw_df), len(norm_df))

    return frames


def load_hindi_indic_climate_stance(
    config_path: str | None = None,
    include_targeted: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    Load Hindi-only Indic Climate Stance records, deduplicated while preserving official gold_test.

    Returns:
        pool_df: Hindi records from train + dev + dev_handcrafted (exact-deduplicated).
        gold_test_df: Official handcrafted Hindi test split (preserved untouched).
        stats: Missing/duplicate inspection statistics.
    """
    frames = load_all_indic_records(config_path)

    pool_parts = [
        frames["train"][frames["train"]["language"] == "hi"],
        frames["dev"][frames["dev"]["language"] == "hi"],
        frames["dev_handcrafted"][frames["dev_handcrafted"]["language"] == "hi"],
    ]
    if not include_targeted:
        pool_parts[0] = pool_parts[0][pool_parts[0]["source_subtype"] != "targeted"]

    pool_raw = pd.concat(pool_parts, ignore_index=True)
    gold_test_df = frames["gold_test"][frames["gold_test"]["language"] == "hi"].copy().reset_index(drop=True)

    # Exact dedup within pool and removal of any overlap with official gold test
    gold_keys = set(gold_test_df["text"].map(exact_dedup_key))
    pool_raw["_dedup_key"] = pool_raw["text"].map(exact_dedup_key)

    n_before = len(pool_raw)
    overlap_with_gold = int(pool_raw["_dedup_key"].isin(gold_keys).sum())
    pool_no_gold = pool_raw[~pool_raw["_dedup_key"].isin(gold_keys)].copy()
    exact_dups_in_pool = int(pool_no_gold["_dedup_key"].duplicated(keep="first").sum())
    pool_df = pool_no_gold.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"]).reset_index(drop=True)

    stats = {
        "hindi_pool_before_dedup": n_before,
        "hindi_pool_overlap_with_gold": overlap_with_gold,
        "hindi_pool_exact_duplicates_removed": exact_dups_in_pool,
        "hindi_pool_after_dedup": len(pool_df),
        "hindi_official_gold_test": len(gold_test_df),
    }
    logger.info("Hindi Indic Climate Stance summary: %s", stats)
    return pool_df, gold_test_df, stats
