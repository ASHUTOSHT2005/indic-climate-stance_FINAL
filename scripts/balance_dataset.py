#!/usr/bin/env python3
"""
Balance the combined_training.csv dataset by undersampling majority classes.
Creates a balanced version for training.
"""

import pandas as pd
from pathlib import Path

INPUT_PATH = Path("data/processed/combined_training.csv")
OUTPUT_PATH = Path("data/processed/combined_training_balanced.csv")

# Load data
df = pd.read_csv(INPUT_PATH)
print("Original distribution:")
print(df['stance'].value_counts())
print()
print("Percentages:")
print(df['stance'].value_counts(normalize=True).mul(100).round(1))
print()
print("By language:")
print(df.groupby(['language', 'stance']).size().unstack(fill_value=0))

# Find minority class size
class_counts = df['stance'].value_counts()
min_count = class_counts.min()
print(f"\nMinority class count: {min_count}")

# Balance by undersampling each class to min_count
balanced_dfs = []
for stance in ['PRO', 'NEUTRAL', 'ANTI']:
    class_df = df[df['stance'] == stance]
    if len(class_df) > min_count:
        sampled = class_df.sample(n=min_count, random_state=42)
    else:
        sampled = class_df
    balanced_dfs.append(sampled)
    print(f"  {stance}: {len(class_df)} -> {len(sampled)}")

balanced_df = pd.concat(balanced_dfs, ignore_index=True)
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nBalanced distribution:")
print(balanced_df['stance'].value_counts())
print(f"Total: {len(balanced_df)}")

# Save
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
balanced_df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved to: {OUTPUT_PATH}")