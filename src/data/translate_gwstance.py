"""Translation and validation workflow for compatible GWStance English sentences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.data.preprocess import DEVANAGARI_RE, exact_dedup_key, normalize_devanagari_text
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("translate_gwstance", "data/manifests/translate_gwstance.log")


def validate_hindi_translation(en_text: str, hi_text: str) -> Tuple[bool, str]:
    """Validate machine-translated Hindi output for non-emptiness, Devanagari script, and length ratio."""
    cleaned = normalize_devanagari_text(hi_text, replace_urls=False)
    if not cleaned:
        return False, "empty_translation"

    deva_chars = len(DEVANAGARI_RE.findall(cleaned))
    alpha_chars = sum(1 for ch in cleaned if ch.isalpha())
    if deva_chars < 5 or (alpha_chars > 0 and deva_chars / alpha_chars < 0.40):
        return False, f"insufficient_devanagari ({deva_chars}/{alpha_chars})"

    en_len = max(1, len(en_text.strip()))
    ratio = len(cleaned) / en_len
    if ratio < 0.25 or ratio > 3.5:
        return False, f"length_ratio_out_of_bounds ({ratio:.2f})"

    return True, "ok"


def translate_gwstance_to_hindi(
    gwstance_df: pd.DataFrame,
    excluded_english_texts: set[str],
    excluded_hindi_keys: set[str],
    config_path: str | None = None,
    batch_size: int = 16,
    max_samples: Optional[int] = None,
    include_held_out: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Translate compatible, non-leaking GWStance English sentences to Hindi and validate outputs.

    Excludes:
    - Held-out test sentences (`in_held_out_test == True`) unless explicitly requested.
    - Any GWStance sentence whose English text already exists in Indic Climate Stance (prevents duplicates/leakage).
    - Sentences with Bayesian confidence below threshold.
    """
    cfg = load_config(config_path)
    out_dir = resolve_path(cfg["paths"]["translated_gwstance_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = cfg["datasets"]["gwstance"]["translation_model"]
    min_conf = float(cfg["datasets"]["gwstance"].get("min_bayesian_confidence", 0.50))

    candidates = gwstance_df.copy()
    if not include_held_out:
        candidates = candidates[~candidates["in_held_out_test"]]
    candidates = candidates[candidates["bayesian_confidence"] >= min_conf]

    # Exclude sentences already represented in Indic Climate Stance
    candidates = candidates[~candidates["text_original"].str.strip().isin(excluded_english_texts)].copy()
    if max_samples is not None:
        candidates = candidates.head(max_samples)

    candidates = candidates.reset_index(drop=True)
    logger.info("Translating %d non-overlapping GWStance sentences using %s", len(candidates), model_name)

    if len(candidates) == 0:
        empty_df = pd.DataFrame()
        manifest = {"model": model_name, "candidates": 0, "valid_translations": 0}
        return empty_df, manifest

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()

    en_texts = candidates["text_original"].tolist()
    translated_texts: List[str] = []

    with torch.no_grad():
        for i in range(0, len(en_texts), batch_size):
            batch = en_texts[i : i + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            gen = model.generate(**enc, max_new_tokens=160, num_beams=4)
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            translated_texts.extend(decoded)

    rows = []
    rejected_reasons: Dict[str, int] = {}
    for idx, row in candidates.iterrows():
        raw_hi = translated_texts[idx]
        norm_hi = normalize_devanagari_text(raw_hi, replace_urls=False)
        valid, reason = validate_hindi_translation(row["text_original"], norm_hi)
        if not valid:
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            continue

        key = exact_dedup_key(norm_hi)
        if key in excluded_hindi_keys:
            rejected_reasons["duplicate_of_existing_hindi"] = rejected_reasons.get("duplicate_of_existing_hindi", 0) + 1
            continue
        excluded_hindi_keys.add(key)

        rows.append(
            {
                "id": f"gw_hi_{row['guid']}",
                "text": norm_hi,
                "text_original": row["text_original"],
                "text_translated_raw": raw_hi,
                "language": "hi",
                "stance": row["stance"],
                "original_label": row["original_label"],
                "dataset_source": "gwstance_translated",
                "article_id": "",
                "group_id": row["group_id"],
                "annotation_level": "sentence",
                "translation_status": f"machine_translated:{model_name}",
                "script": "devanagari",
                "source_subtype": "gwstance_non_overlapping",
                "orig_split": "external_augmentation",
                "text_en": row["text_original"],
                "bt_similarity": "",
                "bayesian_confidence": row["bayesian_confidence"],
                "validation_status": "passed",
            }
        )

    translated_df = pd.DataFrame(rows)
    out_csv = out_dir / "gwstance_translated_hi.csv"
    translated_df.to_csv(out_csv, index=False, encoding="utf-8")

    manifest = {
        "translation_model": model_name,
        "candidates_selected": int(len(candidates)),
        "valid_translations_kept": int(len(translated_df)),
        "rejected_counts": rejected_reasons,
        "stance_distribution": translated_df["stance"].value_counts().to_dict() if len(translated_df) else {},
        "output_csv": str(out_csv),
    }
    with open(out_dir / "translation_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.info("Translated & validated %d/%d GWStance sentences -> %s", len(translated_df), len(candidates), out_csv)
    return translated_df, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate compatible GWStance sentences to Hindi.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap for smoke testing")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gw_csv = resolve_path(cfg["paths"]["gwstance_processed_csv"])
    hi_csv = resolve_path(cfg["paths"]["hindi_processed_csv"])

    gw_df = pd.read_csv(gw_csv, keep_default_na=False)
    hi_df = pd.read_csv(hi_csv, keep_default_na=False)

    excluded_en = set(hi_df["text_en"].astype(str).str.strip()) - {""}
    excluded_hi = set(hi_df["text"].map(exact_dedup_key))

    _, manifest = translate_gwstance_to_hindi(
        gwstance_df=gw_df,
        excluded_english_texts=excluded_en,
        excluded_hindi_keys=excluded_hi,
        config_path=args.config,
        max_samples=args.max_samples,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
