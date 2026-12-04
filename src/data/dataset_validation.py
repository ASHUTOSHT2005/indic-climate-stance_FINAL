"""Dataset validation and leakage-free stratified group splitting utilities."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.label_mapping import CANONICAL_LABELS
from src.data.preprocess import char_ngrams, exact_dedup_key, jaccard_similarity
from src.utils.logging_config import setup_logging

logger = setup_logging("dataset_validation", "data/manifests/dataset_validation.log")


REQUIRED_UNIFIED_FIELDS = [
    "text",
    "text_original",
    "language",
    "stance",
    "original_label",
    "dataset_source",
    "article_id",
    "annotation_level",
    "translation_status",
]


def validate_unified_dataframe(
    df: pd.DataFrame,
    expected_languages: Optional[set[str]] = None,
    require_no_duplicates: bool = True,
) -> Dict[str, object]:
    """Validate schema, labels, missing values, and duplicates on a unified dataset."""
    missing_cols = [c for c in REQUIRED_UNIFIED_FIELDS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required unified columns: {missing_cols}")

    if len(df) == 0:
        raise ValueError("Dataset is empty.")

    empty_text = int((df["text"].astype(str).str.strip() == "").sum())
    if empty_text > 0:
        raise ValueError(f"Found {empty_text} rows with empty normalized text.")

    invalid_stances = set(df["stance"].unique()) - set(CANONICAL_LABELS)
    if invalid_stances:
        raise ValueError(f"Invalid stance labels found: {invalid_stances}")

    if expected_languages is not None:
        bad_langs = set(df["language"].unique()) - expected_languages
        if bad_langs:
            raise ValueError(f"Unexpected languages {bad_langs}; expected subset of {expected_languages}")

    dedup_keys = df["text"].map(exact_dedup_key)
    n_exact_dups = int(dedup_keys.duplicated().sum())
    if require_no_duplicates and n_exact_dups > 0:
        raise ValueError(f"Found {n_exact_dups} exact duplicates in dataset.")

    return {
        "rows": int(len(df)),
        "languages": df["language"].value_counts().to_dict(),
        "stance_distribution": df["stance"].value_counts().to_dict(),
        "exact_duplicates": n_exact_dups,
        "missing_by_column": {col: int((df[col].astype(str).str.strip() == "").sum()) for col in REQUIRED_UNIFIED_FIELDS},
    }


def stratified_group_split(
    df: pd.DataFrame,
    group_col: str = "group_id",
    label_col: str = "stance",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train/val/test without splitting any group across splits.

    Uses article_id when populated, otherwise falls back to group_col / row id.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
        raise ValueError("Split ratios must sum to 1.0")

    work = df.copy()
    if "article_id" in work.columns and group_col in work.columns:
        effective_group = work.apply(
            lambda r: str(r["article_id"]).strip()
            if str(r.get("article_id", "")).strip()
            else (str(r[group_col]).strip() if str(r.get(group_col, "")).strip() else f"row_{r.name}"),
            axis=1,
        )
    elif group_col in work.columns:
        effective_group = work[group_col].astype(str).replace("", np.nan).fillna(pd.Series(work.index.astype(str), index=work.index))
    else:
        effective_group = pd.Series([f"row_{i}" for i in work.index], index=work.index)

    work["_effective_group"] = effective_group

    # Determine majority label per group for stratification
    group_df = (
        work.groupby("_effective_group", sort=True)[label_col]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
        .rename(columns={label_col: "_group_label"})
    )

    min_count = int(group_df["_group_label"].value_counts().min())
    stratify_first = group_df["_group_label"] if min_count >= 2 else None

    train_groups, temp_groups = train_test_split(
        group_df,
        test_size=(val_ratio + test_ratio),
        stratify=stratify_first,
        random_state=seed,
    )

    val_share_in_temp = val_ratio / (val_ratio + test_ratio)
    temp_min = int(temp_groups["_group_label"].value_counts().min()) if len(temp_groups) else 0
    stratify_second = temp_groups["_group_label"] if temp_min >= 2 else None

    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=(1.0 - val_share_in_temp),
        stratify=stratify_second,
        random_state=seed,
    )

    tr_set = set(train_groups["_effective_group"])
    va_set = set(val_groups["_effective_group"])
    te_set = set(test_groups["_effective_group"])

    assert tr_set.isdisjoint(va_set), "Train/Val group leakage detected"
    assert tr_set.isdisjoint(te_set), "Train/Test group leakage detected"
    assert va_set.isdisjoint(te_set), "Val/Test group leakage detected"

    train_df = work[work["_effective_group"].isin(tr_set)].drop(columns=["_effective_group"]).reset_index(drop=True)
    val_df = work[work["_effective_group"].isin(va_set)].drop(columns=["_effective_group"]).reset_index(drop=True)
    test_df = work[work["_effective_group"].isin(te_set)].drop(columns=["_effective_group"]).reset_index(drop=True)

    return train_df, val_df, test_df


def remove_near_duplicates_against_eval(
    train_df: pd.DataFrame,
    eval_dfs: List[pd.DataFrame],
    near_dup_threshold: float = 0.85,
) -> Tuple[pd.DataFrame, int]:
    """Remove any training rows whose 4-gram Jaccard similarity with eval/test splits >= threshold."""
    eval_combined = pd.concat([d for d in eval_dfs if d is not None and len(d) > 0], ignore_index=True)
    eval_ngrams = [(idx, char_ngrams(txt, 4)) for idx, txt in enumerate(eval_combined["text"].tolist())]

    inv_idx: Dict[str, List[int]] = {}
    for eid, grams in eval_ngrams:
        for g in grams:
            inv_idx.setdefault(g, []).append(eid)

    keep_mask = []
    removed = 0
    for txt in train_df["text"].tolist():
        grams = char_ngrams(txt, 4)
        is_dup = False
        if grams:
            cand_counts: Dict[int, int] = {}
            for g in grams:
                for eid in inv_idx.get(g, ()):
                    cand_counts[eid] = cand_counts.get(eid, 0) + 1
            min_inter = int(np.floor(near_dup_threshold * len(grams)))
            for eid, shared in cand_counts.items():
                if shared >= min_inter and jaccard_similarity(grams, eval_ngrams[eid][1]) >= near_dup_threshold:
                    is_dup = True
                    break
        if is_dup:
            removed += 1
            keep_mask.append(False)
        else:
            keep_mask.append(True)

    cleaned = train_df[keep_mask].reset_index(drop=True)
    logger.info("Removed %d near-duplicate rows from training split (threshold=%.2f)", removed, near_dup_threshold)
    return cleaned, removed


def check_cross_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    gold_test_df: Optional[pd.DataFrame] = None,
    near_dup_threshold: float = 0.85,
) -> Dict[str, int]:
    """Verify zero group overlap, zero exact-text overlap, and count near-duplicates across splits."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    if gold_test_df is not None and len(gold_test_df) > 0:
        splits["gold_test"] = gold_test_df

    # 1. Exact text overlap across any pair
    exact_sets = {name: set(df["text"].map(exact_dedup_key)) for name, df in splits.items()}
    exact_overlap = 0
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = exact_sets[names[i]] & exact_sets[names[j]]
            exact_overlap += len(inter)

    # 2. Group overlap across train/val/test
    group_overlap = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            g1 = set(splits[names[i]].get("group_id", pd.Series(dtype=str)).astype(str)) - {""}
            g2 = set(splits[names[j]].get("group_id", pd.Series(dtype=str)).astype(str)) - {""}
            group_overlap += len(g1 & g2)

    # 3. English-source overlap (prevents same translated English item appearing in train and test)
    en_overlap = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if "text_en" in splits[names[i]].columns and "text_en" in splits[names[j]].columns:
                e1 = set(splits[names[i]]["text_en"].astype(str).str.strip()) - {""}
                e2 = set(splits[names[j]]["text_en"].astype(str).str.strip()) - {""}
                en_overlap += len(e1 & e2)

    # 4. Near-duplicate check between train and eval/test splits (4-gram Jaccard using inverted index)
    eval_dfs = [val_df, test_df] + ([gold_test_df] if gold_test_df is not None else [])
    eval_combined = pd.concat(eval_dfs, ignore_index=True)
    eval_ngrams = [(idx, char_ngrams(txt, 4)) for idx, txt in enumerate(eval_combined["text"].tolist())]

    # Build 4-gram inverted index over eval texts for fast exact threshold checking
    inv_idx: Dict[str, List[int]] = {}
    for eid, grams in eval_ngrams:
        for g in grams:
            inv_idx.setdefault(g, []).append(eid)

    near_dups = 0
    for txt in train_df["text"].tolist():
        grams = char_ngrams(txt, 4)
        if not grams:
            continue
        cand_counts: Dict[int, int] = {}
        for g in grams:
            for eid in inv_idx.get(g, ()):
                cand_counts[eid] = cand_counts.get(eid, 0) + 1
        # Only check candidates with enough shared n-grams to possibly pass threshold
        min_inter = int(np.floor(near_dup_threshold * len(grams)))
        for eid, shared in cand_counts.items():
            if shared >= min_inter:
                sim = jaccard_similarity(grams, eval_ngrams[eid][1])
                if sim >= near_dup_threshold:
                    near_dups += 1
                    break

    report = {
        "exact_text_overlap": exact_overlap,
        "group_id_overlap": group_overlap,
        "text_en_overlap": en_overlap,
        "train_vs_eval_near_dups": near_dups,
    }
    logger.info("Cross-split leakage check: %s", report)
    return report
