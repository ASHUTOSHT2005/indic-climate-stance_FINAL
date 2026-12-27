# Evaluation status

The earlier draft reported conflicting macro F1 values of 0.72 and 0.82. Those figures are withdrawn pending a reproducible evaluation. The training inputs and exact split of the published checkpoint have not been independently confirmed.

## Audit of the original Hindi export

At Git revision `347ca12`, 1,151 of 1,242 rows in the labelled Hindi JSONL file had a sample provenance label and included the class in their input prefix. Only 309 distinct cleaned strings appeared. Repeating the seeded row-level split on the Hindi portion produced 234 validation examples out of 249 with identical training text.

The curated input excludes these generated rows. Normalization and deduplication leave 89 weakly labelled examples, of which only two are Anti. The seeded test partition has no Anti examples. These inputs cannot establish three-class performance. The original unlabelled evaluation CSV contained 20 unique texts across 1,000 IDs. It is a regression fixture only.

## Before reporting accuracy

1. Record dataset versions, rights, provenance, stance target and label definitions. Collect independent Hindi and Bengali examples in all classes, especially genuine opposition to climate action.
2. Have fluent annotators independently label the examples and reconcile disagreements. Keep this test set out of model and threshold selection.
3. Group translations, near duplicates and source articles together. Check overlap with all training and validation sources, including the original checkpoint if reused.
4. Publish the exact checkpoint revision, split manifest, per-language confusion matrices, support, per-class recall and macro F1. Report validation and held-out test results separately.

Historical drafts and raw intermediate files remain in Git history. The hosted application uses the previously published checkpoint until a new one is explicitly selected. Data cleanup cannot change weights that were already trained.
