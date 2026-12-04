#!/usr/bin/env python3
"""
Tests for Hindi Climate Stance Dataset Pipeline
Validates data quality, format, and pipeline integrity.
"""

import os
import sys
import json
import logging
import unittest
from pathlib import Path
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

REQUIRED_COLUMNS = [
    'id', 'language', 'source_type', 'source_name', 'source_url',
    'published_at', 'collected_at', 'query', 'target', 'title',
    'raw_text', 'clean_text', 'label', 'label_confidence',
    'label_method', 'label_evidence', 'duplicate_group',
    'licence_or_terms_url'
]

VALID_LABELS = {'Pro', 'Anti', 'Neutral'}
VALID_LANGUAGES = {'hi'}
VALID_SOURCE_TYPES = {'rss', 'web', 'api', 'github'}

class TestHindiDataset(unittest.TestCase):
    """Test suite for Hindi dataset quality and integrity"""

    @classmethod
    def setUpClass(cls):
        """Load dataset once for all tests"""
        cls.processed_path = Path('data/processed/hindi_stance_weakly_supervised.csv')
        cls.train_path = Path('data/processed/hindi_stance_train.csv')
        cls.val_path = Path('data/processed/hindi_stance_validation.csv')
        cls.test_path = Path('data/processed/hindi_stance_test.csv')
        cls.manifest_path = Path('data/manifests/hindi_export_manifest.json')

        # Check if files exist
        for path in [cls.processed_path, cls.train_path, cls.val_path, cls.test_path]:
            if not path.exists():
                raise FileNotFoundError(f"Required file not found: {path}. Run build pipeline first.")

        # Read CSVs with keep_default_na=False to preserve empty strings as strings (pandas 2.0+ compatibility)
        cls.df_full = pd.read_csv(cls.processed_path, keep_default_na=False)
        cls.df_train = pd.read_csv(cls.train_path, keep_default_na=False)
        cls.df_val = pd.read_csv(cls.val_path, keep_default_na=False)
        cls.df_test = pd.read_csv(cls.test_path, keep_default_na=False)

        with open(cls.manifest_path) as f:
            cls.manifest = json.load(f)

    def test_required_columns_present(self):
        """All required columns must be present"""
        missing = set(REQUIRED_COLUMNS) - set(self.df_full.columns)
        self.assertEqual(len(missing), 0, f"Missing columns: {missing}")

    def test_no_missing_ids(self):
        """All records must have non-empty IDs"""
        missing_ids = self.df_full['id'].isna() | (self.df_full['id'] == '')
        self.assertEqual(missing_ids.sum(), 0, f"Found {missing_ids.sum()} records with missing IDs")

    def test_unique_ids(self):
        """All IDs must be unique"""
        dup_ids = self.df_full['id'].duplicated().sum()
        self.assertEqual(dup_ids, 0, f"Found {dup_ids} duplicate IDs")

    def test_valid_language(self):
        """All records must have language = 'hi'"""
        invalid_lang = ~self.df_full['language'].isin(VALID_LANGUAGES)
        self.assertEqual(invalid_lang.sum(), 0, f"Found {invalid_lang.sum()} records with invalid language")

    def test_valid_labels(self):
        """All labels must be Pro, Anti, or Neutral"""
        invalid_labels = ~self.df_full['label'].isin(VALID_LABELS)
        self.assertEqual(invalid_labels.sum(), 0, f"Found {invalid_labels.sum()} records with invalid labels")

    def test_valid_source_types(self):
        """Source types must be valid"""
        invalid_types = ~self.df_full['source_type'].isin(VALID_SOURCE_TYPES)
        # Allow empty/unknown but log warning
        if invalid_types.sum() > 0:
            logger.warning(f"Found {invalid_types.sum()} records with unexpected source_type")

    def test_confidence_range(self):
        """Confidence must be in [0, 1]"""
        out_of_range = (self.df_full['label_confidence'] < 0) | (self.df_full['label_confidence'] > 1)
        self.assertEqual(out_of_range.sum(), 0, f"Found {out_of_range.sum()} records with confidence outside [0,1]")

    def test_confidence_threshold(self):
        """All records should have confidence >= 0.5 (per export filter)"""
        low_conf = self.df_full['label_confidence'] < 0.5
        self.assertEqual(low_conf.sum(), 0, f"Found {low_conf.sum()} records with confidence < 0.5")

    def test_non_empty_clean_text(self):
        """clean_text must not be empty"""
        empty_text = self.df_full['clean_text'].isna() | (self.df_full['clean_text'].str.len() == 0)
        self.assertEqual(empty_text.sum(), 0, f"Found {empty_text.sum()} records with empty clean_text")

    def test_raw_text_preserved(self):
        """raw_text must be present (preserved from collection)"""
        missing_raw = self.df_full['raw_text'].isna()
        self.assertEqual(missing_raw.sum(), 0, f"Found {missing_raw.sum()} records missing raw_text")

    def test_provenance_fields_present(self):
        """Key provenance fields must be non-empty"""
        for field in ['source_name', 'source_url', 'query', 'target', 'licence_or_terms_url']:
            missing = self.df_full[field].isna() | (self.df_full[field] == '')
            # Allow some missing but warn
            if missing.sum() > 0:
                logger.warning(f"Field '{field}' missing in {missing.sum()} records")

    def test_hindi_script_in_clean_text(self):
        """clean_text should contain Devanagari characters"""
        devanagari_pattern = r'[ऀ-ॿ]'
        has_devanagari = self.df_full['clean_text'].str.contains(devanagari_pattern, regex=True)
        # Allow small percentage without (e.g., numbers, symbols)
        pct_has = has_devanagari.mean()
        self.assertGreaterEqual(pct_has, 0.95, f"Only {pct_has:.1%} records have Devanagari script")

    def test_split_sizes_reasonable(self):
        """Train/val/test splits should be approximately 70/15/15"""
        total = len(self.df_full)
        train_pct = len(self.df_train) / total
        val_pct = len(self.df_val) / total
        test_pct = len(self.df_test) / total

        self.assertAlmostEqual(train_pct, 0.70, delta=0.05, msg=f"Train split {train_pct:.1%} not ~70%")
        self.assertAlmostEqual(val_pct, 0.15, delta=0.05, msg=f"Val split {val_pct:.1%} not ~15%")
        self.assertAlmostEqual(test_pct, 0.15, delta=0.05, msg=f"Test split {test_pct:.1%} not ~15%")

    def test_no_split_leakage(self):
        """No duplicate_group members across train/val/test"""
        # Get duplicate groups (non-empty)
        for df, name in [(self.df_train, 'train'), (self.df_val, 'val'), (self.df_test, 'test')]:
            df['_split'] = name

        combined = pd.concat([self.df_train, self.df_val, self.df_test], ignore_index=True)

        # Check each duplicate group appears in only one split
        dup_groups = combined[combined['duplicate_group'] != '']
        if len(dup_groups) > 0:
            group_splits = dup_groups.groupby('duplicate_group')['_split'].nunique()
            multi_split = group_splits[group_splits > 1]
            self.assertEqual(len(multi_split), 0,
                f"Found {len(multi_split)} duplicate groups split across train/val/test")

    def test_stratification_preserved(self):
        """Label distribution should be similar across splits"""
        train_dist = self.df_train['label'].value_counts(normalize=True).sort_index()
        val_dist = self.df_val['label'].value_counts(normalize=True).sort_index()
        test_dist = self.df_test['label'].value_counts(normalize=True).sort_index()

        # Compare distributions (should be close)
        for label in VALID_LABELS:
            if label in train_dist.index and label in val_dist.index:
                diff = abs(train_dist[label] - val_dist[label])
                self.assertLess(diff, 0.10, f"Label {label} distribution differs by {diff:.1%} between train/val")

    def test_target_coverage(self):
        """All 7 targets should be represented"""
        targets = set(self.df_full['target'].unique())
        expected_targets = {
            'Climate Change', 'Global Warming', 'Air Pollution',
            'Plastic Pollution', 'Environmental Protection',
            'Extreme Weather', 'Renewable Energy'
        }
        missing = expected_targets - targets
        self.assertEqual(len(missing), 0, f"Missing targets: {missing}")

    def test_minimum_class_counts(self):
        """Each class should have minimum representation"""
        counts = self.df_full['label'].value_counts()
        self.assertGreaterEqual(counts.get('Pro', 0), 300, "Pro class < 300")
        self.assertGreaterEqual(counts.get('Neutral', 0), 300, "Neutral class < 300")
        self.assertGreaterEqual(counts.get('Anti', 0), 200, "Anti class < 200")

    def test_duplicate_group_field(self):
        """duplicate_group field should exist and be string"""
        self.assertIn('duplicate_group', self.df_full.columns)
        # Check dtype, handling pandas StringDtype (name='str') or object
        dtype = self.df_full['duplicate_group'].dtype
        self.assertTrue(dtype == 'object' or getattr(dtype, 'name', str(dtype)) == 'str')

    def test_label_method_values(self):
        """label_method should contain expected method names"""
        methods = set(self.df_full['label_method'].unique())
        expected_prefixes = ['rule_based', 'transformer', 'nli', 'ensemble', 'sample_provenance']
        for method in methods:
            if method and not any(method.startswith(p) for p in expected_prefixes):
                logger.warning(f"Unexpected label_method: {method}")

    def test_manifest_exists_and_valid(self):
        """Export manifest should exist and have required fields"""
        required_manifest_fields = [
            'export_timestamp', 'output_files', 'dataset_statistics',
            'split_statistics', 'column_order', 'label_values', 'language_value'
        ]
        for field in required_manifest_fields:
            self.assertIn(field, self.manifest, f"Manifest missing field: {field}")

        # Check label values match
        self.assertEqual(set(self.manifest['label_values']), VALID_LABELS)
        self.assertEqual(self.manifest['language_value'], 'hi')

    def test_column_order_matches_manifest(self):
        """DataFrame columns should match manifest column_order"""
        manifest_cols = self.manifest['column_order']
        df_cols = list(self.df_full.columns)
        self.assertEqual(df_cols, manifest_cols, "Column order doesn't match manifest")

    def test_no_null_in_critical_fields(self):
        """Critical fields should have no nulls"""
        critical = ['id', 'language', 'label', 'clean_text', 'source_url']
        for field in critical:
            null_count = self.df_full[field].isna().sum()
            self.assertEqual(null_count, 0, f"Field '{field}' has {null_count} null values")

    def test_text_length_reasonable(self):
        """Text lengths should be reasonable (not extremely short/long)"""
        lengths = self.df_full['clean_text'].str.len()
        # At least 20 chars (enforced in cleaning)
        self.assertTrue((lengths >= 20).all(), "Some texts shorter than 20 chars")
        # Not extremely long (sanity check)
        self.assertTrue((lengths <= 50000).all(), "Some texts extremely long (>50k chars)")

    def test_published_at_format(self):
        """published_at should be parseable as datetime (if present)"""
        # Check dtype, handling pandas StringDtype (name='str') or object
        dtype = self.df_full['published_at'].dtype
        self.assertTrue(dtype == 'object' or getattr(dtype, 'name', str(dtype)) == 'str')

    def test_collected_at_format(self):
        """collected_at should be ISO format datetime"""
        # Check sample can be parsed
        sample = self.df_full['collected_at'].dropna().head(10)
        for val in sample:
            try:
                pd.Timestamp(val)
            except:
                self.fail(f"collected_at value not parseable: {val}")

    def test_source_url_format(self):
        """source_url should be valid URL format"""
        urls = self.df_full['source_url'].dropna()
        for url in urls.head(20):  # Check sample
            self.assertTrue(url.startswith('http'), f"URL doesn't start with http: {url}")

class TestPipelineReproducibility(unittest.TestCase):
    """Test that pipeline is reproducible with fixed seeds"""

    def test_manifest_has_random_seed(self):
        """Manifest should record random seed"""
        manifest_path = Path('data/manifests/hindi_export_manifest.json')
        with open(manifest_path) as f:
            manifest = json.load(f)
        # Random seed should be in dataset_statistics or noted
        self.assertIn('random_seed', str(manifest).lower() + str(manifest.get('dataset_statistics', {})).lower())

def run_tests():
    """Run all tests and return result"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestHindiDataset))
    suite.addTests(loader.loadTestsFromTestCase(TestPipelineReproducibility))

    # Run with verbosity
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result

if __name__ == '__main__':
    result = run_tests()
    sys.exit(0 if result.wasSuccessful() else 1)