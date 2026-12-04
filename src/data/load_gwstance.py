"""Loader and analyzer for the GWStance (GWSD) dataset."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Tuple

import pandas as pd

from src.data.label_mapping import CANONICAL_LABELS, map_label
from src.data.preprocess import exact_dedup_key, normalize_devanagari_text
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("load_gwstance", "data/manifests/load_gwstance.log")


def _worker_majority(row: pd.Series) -> Tuple[str, float]:
    votes = [str(row[f"worker_{i}"]).strip().lower() for i in range(8) if str(row.get(f"worker_{i}", "")).strip()]
    if not votes:
        return "", 0.0
    counts = Counter(votes)
    label, count = counts.most_common(1)[0]
    return label, count / len(votes)


def load_gwstance(
    config_path: str | None = None,
    min_confidence: float | None = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Load GWSD.tsv from GWStance, separating screening rows and preserving sentence-level granularity.

    GWStance annotations are sentence-level (target: "global warming is a serious concern"),
    annotated by 8 MTurk crowdworkers + Bayesian item-response posterior probabilities.
    """
    cfg = load_config(config_path)
    gw_dir = resolve_path(cfg["paths"]["gwstance_raw_dir"])
    gwsd_path = gw_dir / cfg["datasets"]["gwstance"]["gwsd_file"]
    if min_confidence is None:
        min_confidence = float(cfg["datasets"]["gwstance"].get("min_bayesian_confidence", 0.50))

    if not gwsd_path.exists():
        raise FileNotFoundError(f"GWSD.tsv not found at {gwsd_path}")

    raw_df = pd.read_csv(gwsd_path, sep="\t", keep_default_na=False)
    total_raw = len(raw_df)

    # Identify screening rows (sent_id starts with 's', repeated 50x, empty Bayesian probs)
    is_screen = raw_df["sent_id"].astype(str).str.startswith("s") | (raw_df["agree"].astype(str).str.strip() == "")
    n_screening = int(is_screen.sum())
    df = raw_df[~is_screen].copy()

    records = []
    n_low_conf = 0
    for _, row in df.iterrows():
        sent = str(row["sentence"]).strip()
        if not sent:
            continue

        p_agree = float(row["agree"])
        p_disagree = float(row["disagree"])
        p_neutral = float(row["neutral"])
        probs = {"agree": p_agree, "disagree": p_disagree, "neutral": p_neutral}
        orig_label = max(probs, key=probs.get)
        conf = probs[orig_label]
        if conf < min_confidence:
            n_low_conf += 1

        stance = map_label(orig_label, source="gwstance")
        if stance not in CANONICAL_LABELS:
            continue

        maj_vote, maj_share = _worker_majority(row)
        in_held_out = str(row["in_held_out_test"]).strip().lower() == "true"

        records.append(
            {
                "id": f"gwstance_{row['guid']}",
                "guid": str(row["guid"]),
                "round": int(row["round"]),
                "batch": int(row["batch"]),
                "sent_id": str(row["sent_id"]),
                "text": normalize_devanagari_text(sent, replace_urls=False),
                "text_original": sent,
                "language": "en",
                "stance": stance,
                "original_label": orig_label,
                "bayesian_confidence": round(conf, 6),
                "prob_agree": p_agree,
                "prob_disagree": p_disagree,
                "prob_neutral": p_neutral,
                "worker_majority_label": maj_vote,
                "worker_agreement": round(maj_share, 4),
                "in_held_out_test": in_held_out,
                "dataset_source": "gwstance",
                "article_id": "",  # GWSD provides sentence-level guid only, no article IDs
                "group_id": f"gwstance_{row['guid']}",
                "annotation_level": "sentence",
                "translation_status": "original_en",
            }
        )

    out_df = pd.DataFrame(records)
    out_df["_dedup_key"] = out_df["text_original"].map(exact_dedup_key)
    n_exact_dups = int(out_df["_dedup_key"].duplicated(keep="first").sum())
    # Keep higher-confidence row when an identical sentence appears twice across batches
    out_df = (
        out_df.sort_values("bayesian_confidence", ascending=False)
        .drop_duplicates(subset=["_dedup_key"], keep="first")
        .drop(columns=["_dedup_key"])
        .sort_values("id")
        .reset_index(drop=True)
    )

    stats = {
        "gwstance_total_raw_rows": total_raw,
        "gwstance_screening_rows_excluded": n_screening,
        "gwstance_annotated_rows": len(df),
        "gwstance_exact_duplicates_removed": n_exact_dups,
        "gwstance_unique_sentences": len(out_df),
        "gwstance_held_out_test": int(out_df["in_held_out_test"].sum()),
        "gwstance_train_candidate": int((~out_df["in_held_out_test"]).sum()),
        "gwstance_below_conf_threshold": n_low_conf,
    }
    logger.info("GWStance load summary: %s", stats)
    return out_df, stats
