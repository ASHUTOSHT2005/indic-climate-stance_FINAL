#!/usr/bin/env python3
"""
Hindi Dataset Export Script
Creates final processed dataset and train/validation/test splits with no leakage.
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import defaultdict

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/manifests/export.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class HindiDatasetExporter:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.stats = {}
        np.random.seed(random_seed)

    def load_labeled_data(self, input_path: str) -> pd.DataFrame:
        """Load labeled records"""
        records = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return pd.DataFrame(records)

    def filter_valid_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter to only valid Hindi records with valid labels"""
        initial_count = len(df)

        # Valid labels only
        valid_labels = {'Pro', 'Anti', 'Neutral'}
        df = df[df['label'].isin(valid_labels)].copy()

        # Hindi language only
        df = df[df['language'] == 'hi'].copy()

        # Non-empty clean_text
        df = df[df['clean_text'].str.len() > 0].copy()

        # Non-empty id
        df = df[df['id'].str.len() > 0].copy()

        # Remove records with confidence < 0.5 (very uncertain)
        df = df[df['label_confidence'] >= 0.5].copy()

        final_count = len(df)
        logger.info(f"Filtered {initial_count - final_count} invalid records. Retained: {final_count}")

        self.stats['initial_records'] = initial_count
        self.stats['filtered_records'] = final_count
        self.stats['removed_invalid'] = initial_count - final_count

        return df

    def create_duplicate_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """Assign group IDs for duplicate groups to prevent leakage"""
        df = df.copy()

        # For records with duplicate_group, use that as group identifier
        # For records without, each is its own group
        df['split_group'] = df.apply(
            lambda row: row['duplicate_group'] if row['duplicate_group'] else f"single_{row['id']}",
            axis=1
        )

        # Count groups
        group_counts = df['split_group'].value_counts()
        self.stats['num_split_groups'] = len(group_counts)
        self.stats['max_group_size'] = int(group_counts.max())
        self.stats['single_record_groups'] = int((group_counts == 1).sum())

        logger.info(f"Split groups: {self.stats['num_split_groups']} (max size: {self.stats['max_group_size']})")

        return df

    def stratified_group_split(self, df: pd.DataFrame,
                                train_ratio: float = 0.7,
                                val_ratio: float = 0.15,
                                test_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split by groups to prevent leakage, stratified by label when possible"""

        # Get unique groups with their labels (majority label per group)
        group_labels = df.groupby('split_group')['label'].agg(lambda x: x.mode().iloc[0]).reset_index()
        group_labels.columns = ['split_group', 'group_label']

        # Check if stratification is possible (each class needs at least 2 members)
        label_counts = group_labels['group_label'].value_counts()
        min_class_count = label_counts.min()
        can_stratify = min_class_count >= 2

        if not can_stratify:
            logger.warning(f"Cannot stratify: minimum class count is {min_class_count} (need >= 2). Using random split.")
            # Random split without stratification
            train_groups, temp_groups = train_test_split(
                group_labels,
                test_size=(val_ratio + test_ratio),
                random_state=self.random_seed
            )

            val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
            # Also check if second split can be stratified
            temp_label_counts = temp_groups['group_label'].value_counts()
            temp_min_class_count = temp_label_counts.min() if len(temp_label_counts) > 0 else 0
            can_stratify_second = temp_min_class_count >= 2

            if can_stratify_second:
                val_groups, test_groups = train_test_split(
                    temp_groups,
                    test_size=(1 - val_ratio_adjusted),
                    stratify=temp_groups['group_label'],
                    random_state=self.random_seed
                )
            else:
                val_groups, test_groups = train_test_split(
                    temp_groups,
                    test_size=(1 - val_ratio_adjusted),
                    random_state=self.random_seed
                )
        else:
            # First split: train vs (val+test)
            train_groups, temp_groups = train_test_split(
                group_labels,
                test_size=(val_ratio + test_ratio),
                stratify=group_labels['group_label'],
                random_state=self.random_seed
            )

            # Second split: val vs test
            val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
            # Check if second split can be stratified
            temp_label_counts = temp_groups['group_label'].value_counts()
            temp_min_class_count = temp_label_counts.min() if len(temp_label_counts) > 0 else 0
            can_stratify_second = temp_min_class_count >= 2

            if can_stratify_second:
                val_groups, test_groups = train_test_split(
                    temp_groups,
                    test_size=(1 - val_ratio_adjusted),
                    stratify=temp_groups['group_label'],
                    random_state=self.random_seed
                )
            else:
                val_groups, test_groups = train_test_split(
                    temp_groups,
                    test_size=(1 - val_ratio_adjusted),
                    random_state=self.random_seed
                )

        # Map back to records
        train_ids = set(train_groups['split_group'])
        val_ids = set(val_groups['split_group'])
        test_ids = set(test_groups['split_group'])

        train_df = df[df['split_group'].isin(train_ids)].copy()
        val_df = df[df['split_group'].isin(val_ids)].copy()
        test_df = df[df['split_group'].isin(test_ids)].copy()

        # Verify no overlap
        train_groups_set = set(train_df['split_group'])
        val_groups_set = set(val_df['split_group'])
        test_groups_set = set(test_df['split_group'])

        assert train_groups_set.isdisjoint(val_groups_set), "Train/Val group overlap!"
        assert train_groups_set.isdisjoint(test_groups_set), "Train/Test group overlap!"
        assert val_groups_set.isdisjoint(test_groups_set), "Val/Test group overlap!"

        logger.info(f"Split sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

        self.stats['train_size'] = len(train_df)
        self.stats['val_size'] = len(val_df)
        self.stats['test_size'] = len(test_df)

        return train_df, val_df, test_df

    def prepare_final_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select and order final columns for export"""
        # Required columns in order
        columns = [
            'id', 'language', 'source_type', 'source_name', 'source_url',
            'published_at', 'collected_at', 'query', 'target', 'title',
            'raw_text', 'clean_text', 'label', 'label_confidence',
            'label_method', 'label_evidence', 'duplicate_group',
            'licence_or_terms_url'
        ]

        # Ensure all columns exist
        for col in columns:
            if col not in df.columns:
                df[col] = ''

        # Convert all string-like columns to object dtype and fill NaN with empty string
        # This ensures consistent behavior when reading back with pd.read_csv
        for col in ['duplicate_group', 'published_at', 'collected_at', 'query', 'target', 'title',
                    'raw_text', 'clean_text', 'label', 'label_method', 'label_evidence',
                    'licence_or_terms_url', 'source_name', 'source_url', 'source_type', 'language', 'id']:
            if col in df.columns:
                # Convert to object dtype first, then fillna
                df[col] = df[col].astype('object').fillna('')

        return df[columns].copy()

    def export_splits(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                      full_df: pd.DataFrame):
        """Export all dataset files"""
        output_dir = Path('data/processed')
        output_dir.mkdir(parents=True, exist_ok=True)

        # Prepare columns
        train_final = self.prepare_final_columns(train_df)
        val_final = self.prepare_final_columns(val_df)
        test_final = self.prepare_final_columns(test_df)
        full_final = self.prepare_final_columns(full_df)

        # Export full dataset
        full_path = output_dir / 'hindi_stance_weakly_supervised.csv'
        full_final.to_csv(full_path, index=False, encoding='utf-8')
        logger.info(f"Exported full dataset: {full_path} ({len(full_final)} records)")

        # Export splits
        train_path = output_dir / 'hindi_stance_train.csv'
        train_final.to_csv(train_path, index=False, encoding='utf-8')
        logger.info(f"Exported train split: {train_path} ({len(train_final)} records)")

        val_path = output_dir / 'hindi_stance_validation.csv'
        val_final.to_csv(val_path, index=False, encoding='utf-8')
        logger.info(f"Exported validation split: {val_path} ({len(val_final)} records)")

        test_path = output_dir / 'hindi_stance_test.csv'
        test_final.to_csv(test_path, index=False, encoding='utf-8')
        logger.info(f"Exported test split: {test_path} ({len(test_final)} records)")

        return {
            'full': str(full_path),
            'train': str(train_path),
            'validation': str(val_path),
            'test': str(test_path)
        }

    def generate_split_statistics(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict:
        """Generate statistics for each split"""
        stats = {}

        for name, df in [('train', train_df), ('validation', val_df), ('test', test_df)]:
            label_dist = df['label'].value_counts().to_dict()
            target_dist = df['target'].value_counts().to_dict()
            source_dist = df['source_name'].value_counts().to_dict()
            method_dist = df['label_method'].value_counts().to_dict()
            confidence_stats = {
                'mean': float(df['label_confidence'].mean()),
                'median': float(df['label_confidence'].median()),
                'std': float(df['label_confidence'].std())
            }

            stats[name] = {
                'size': len(df),
                'label_distribution': label_dist,
                'target_distribution': target_dist,
                'source_distribution': source_dist,
                'method_distribution': method_dist,
                'confidence_stats': confidence_stats
            }

        return stats

    def save_manifest(self, output_paths: Dict, split_stats: Dict):
        """Save export manifest"""
        manifest = {
            'export_timestamp': datetime.now().isoformat(),
            'random_seed': self.random_seed,
            'output_files': output_paths,
            'dataset_statistics': self.stats,
            'split_statistics': split_stats,
            'column_order': [
                'id', 'language', 'source_type', 'source_name', 'source_url',
                'published_at', 'collected_at', 'query', 'target', 'title',
                'raw_text', 'clean_text', 'label', 'label_confidence',
                'label_method', 'label_evidence', 'duplicate_group',
                'licence_or_terms_url'
            ],
            'label_values': ['Pro', 'Anti', 'Neutral'],
            'language_value': 'hi',
            'notes': 'All labels are weakly supervised (automatically generated). Human audit recommended before gold-standard use.'
        }

        manifest_path = Path('data/manifests/hindi_export_manifest.json')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved export manifest: {manifest_path}")

    def run_export(self, input_path: str):
        """Run complete export pipeline"""
        logger.info("Starting dataset export...")

        # Load data
        df = self.load_labeled_data(input_path)
        logger.info(f"Loaded {len(df)} labeled records")

        # Filter valid records
        df = self.filter_valid_records(df)

        # Create duplicate groups for split
        df = self.create_duplicate_groups(df)

        # Stratified group split
        train_df, val_df, test_df = self.stratified_group_split(df)

        # Export
        output_paths = self.export_splits(train_df, val_df, test_df, df)

        # Generate split statistics
        split_stats = self.generate_split_statistics(train_df, val_df, test_df)

        # Save manifest
        self.save_manifest(output_paths, split_stats)

        logger.info("Export complete!")
        return output_paths, split_stats

def main():
    exporter = HindiDatasetExporter(random_seed=42)
    output_paths, split_stats = exporter.run_export(
        input_path='data/interim/hindi/hindi_labeled.jsonl'
    )

    print(f"\n=== Export Summary ===")
    for name, path in output_paths.items():
        print(f"  {name}: {path}")

    print(f"\nSplit Statistics:")
    for split, stats in split_stats.items():
        print(f"  {split}: {stats['size']} records")
        print(f"    Labels: {stats['label_distribution']}")
        print(f"    Mean confidence: {stats['confidence_stats']['mean']:.3f}")

if __name__ == '__main__':
    main()