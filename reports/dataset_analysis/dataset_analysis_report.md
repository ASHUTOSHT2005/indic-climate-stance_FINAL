# Dataset Analysis Report: Indic Climate Stance & GWStance

## 1. Overview & Provenance
- **Total integrated records (Indic Climate Stance all splits + GWStance unique annotated):** 33,519
- **Indic Climate Stance total (hi + bn + en):** 31,477
- **GWStance unique annotated sentences (`GWSD.tsv` excluding 250 screening rows & 8 exact repeats):** 2,042
- **Existing project weakly supervised Hindi dataset (`hindi_stance_weakly_supervised.csv`):** 1,242 records (preserved untouched)

## 2. Language Counts
- **Hindi (`hi`):** 12,762
- **Bengali (`bn`):** 12,326
- **English (`en`):** 8,431

### Hindi Script Breakdown (Indic Climate Stance)
- `devanagari`: 9,343
- `latin`: 2,403
- `mixed`: 1,015
- `other`: 1

## 3. Stance Class Distribution (Canonical Mapping)
- **PRO:** 19,058
- **ANTI:** 4,938
- **NEUTRAL:** 9,523

## 4. Missing-Value & Duplicate Statistics
```json
{
  "missing": {
    "indic_train_empty_text": 0,
    "indic_train_empty_label": 0,
    "gwstance_empty_sentence": 0,
    "gwstance_empty_bayesian_probs_screening": 250
  },
  "duplicates": {
    "indic_all_exact_text_dups": 263,
    "indic_hindi_exact_text_dups": 0,
    "gwstance_screening_repeats": 250,
    "gwstance_annotated_exact_dups": 8,
    "gwstance_already_in_indic_climate_stance_en": 1987
  }
}
```

## 5. Dataset-wise Class Distribution
```json
{
  "gwstance": {
    "ANTI": 397,
    "NEUTRAL": 871,
    "PRO": 774
  },
  "indic_climate_stance": {
    "ANTI": 4541,
    "NEUTRAL": 8652,
    "PRO": 18284
  }
}
```

## 6. Original vs. Translated Distribution
```json
{
  "machine_translated": 12630,
  "original_en": 8431,
  "transliterated": 4339,
  "synthetic": 3893,
  "codemixed": 2370,
  "original_bn": 1649,
  "original_hi": 207
}
```

## 7. Annotation Granularity Distribution
```json
{
  "tweet": 14077,
  "sentence": 9583,
  "synthetic_comment": 5717,
  "headline_or_lead": 3728,
  "comment": 414
}
```

## 8. Key Methodological Findings & Limitations
1. **Indic Climate Stance HF URL vs GitHub Repo:** `https://huggingface.co/Aakash25-11-04/Climate_Stance_Indic` hosts the trained ensemble model; the raw/processed splits live in its companion GitHub repository `https://github.com/Aakash25-11-04/Climate_Stance_Indic`.
2. **GWStance Overlap:** Out of 2,042 unique non-screening sentences in `GWSD.tsv`, **1,987** are already incorporated in Indic Climate Stance (`source='gwsd'`). Therefore, naive merging would cause massive cross-dataset duplication and train/test leakage.
3. **Annotation Granularity:** Both GWStance (`GWSD.tsv`) and Indic Climate Stance contain sentence/comment/headline-level annotations rather than full multi-sentence news article IDs. Indic Climate Stance provides `group_id` linking translations/transliterations/code-mixed variants of the same item.
4. **Synthetic & Translated Provenance:** Indic Climate Stance Hindi contains machine-translated (NLLB-200), transliterated (Romanized), code-mixed, synthetic/template, and targeted contrast examples alongside handcrafted validation/gold test sets.
5. **Pandas `None` String Hazard:** In Indic Climate Stance, the neutral label string `'None'` must be read with `keep_default_na=False` so pandas does not coerce it to `NaN`.