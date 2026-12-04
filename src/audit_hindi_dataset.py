#!/usr/bin/env python3
"""
Hindi Dataset Quality Audit Script
Performs stratified sampling, statistics calculation, and generates audit reports.
"""

import os
import sys
import json
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np
from collections import Counter
import hashlib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/manifests/audit.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class AuditSample:
    """Single audit sample record"""
    id: str
    source_url: str
    source_name: str
    target: str
    text: str
    auto_label: str
    confidence: float
    evidence: str
    label_method: str
    language: str
    query: str
    collected_at: str

class HindiDatasetAuditor:
    def __init__(self, sample_fraction: float = 0.1, random_seed: int = 42):
        self.sample_fraction = sample_fraction
        self.random_seed = random_seed
        self.stats = {}
        random.seed(random_seed)
        np.random.seed(random_seed)

    def load_labeled_data(self, input_path: str) -> pd.DataFrame:
        """Load labeled records"""
        records = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return pd.DataFrame(records)

    def stratified_sample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create stratified sample by label and target"""
        samples = []

        for (label, target), group in df.groupby(['label', 'target']):
            n_samples = max(1, int(len(group) * self.sample_fraction))
            n_samples = min(n_samples, len(group))
            sampled = group.sample(n=n_samples, random_state=self.random_seed)
            samples.append(sampled)

        sample_df = pd.concat(samples, ignore_index=True)
        logger.info(f"Stratified sample: {len(sample_df)} records from {len(df)} total")
        return sample_df

    def create_audit_csv(self, sample_df: pd.DataFrame, output_path: str):
        """Create easy-to-review CSV for human audit"""
        audit_records = []

        for _, row in sample_df.iterrows():
            audit_records.append({
                'id': row['id'],
                'source_url': row['source_url'],
                'source_name': row['source_name'],
                'target': row['target'],
                'text': row['clean_text'],
                'auto_label': row['label'],
                'confidence': row['label_confidence'],
                'evidence': row['label_evidence'],
                'label_method': row['label_method'],
                'language': row['language'],
                'query': row['query'],
                'collected_at': row['collected_at'],
                'human_label': '',  # For human annotator
                'human_notes': ''   # For human annotator
            })

        audit_df = pd.DataFrame(audit_records)
        audit_df.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"Saved audit CSV to {output_path}")

    def calculate_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate comprehensive dataset statistics"""
        stats = {}

        # Basic counts
        stats['total_records'] = len(df)
        stats['unique_sources'] = df['source_name'].nunique()
        stats['unique_targets'] = df['target'].nunique()
        stats['unique_queries'] = df['query'].nunique()

        # Label distribution
        label_counts = df['label'].value_counts().to_dict()
        stats['label_distribution'] = label_counts

        # Label distribution by target
        stats['label_by_target'] = df.groupby(['target', 'label']).size().unstack(fill_value=0).to_dict()

        # Source distribution
        stats['source_distribution'] = df['source_name'].value_counts().to_dict()
        stats['source_type_distribution'] = df['source_type'].value_counts().to_dict()

        # Target distribution
        stats['target_distribution'] = df['target'].value_counts().to_dict()

        # Query distribution
        stats['query_distribution'] = df['query'].value_counts().head(20).to_dict()

        # Confidence statistics
        confidence_bins = pd.cut(df['label_confidence'], bins=[0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]).value_counts().sort_index()
        # Convert Interval keys to strings for JSON serialization
        confidence_bins_dict = {str(k): int(v) for k, v in confidence_bins.items()}

        stats['confidence_stats'] = {
            'mean': float(df['label_confidence'].mean()),
            'median': float(df['label_confidence'].median()),
            'std': float(df['label_confidence'].std()),
            'min': float(df['label_confidence'].min()),
            'max': float(df['label_confidence'].max()),
            'percentiles': {
                '25': float(df['label_confidence'].quantile(0.25)),
                '50': float(df['label_confidence'].quantile(0.50)),
                '75': float(df['label_confidence'].quantile(0.75)),
                '90': float(df['label_confidence'].quantile(0.90)),
                '95': float(df['label_confidence'].quantile(0.95))
            },
            'confidence_bins': confidence_bins_dict
        }

        # Method distribution
        stats['method_distribution'] = df['label_method'].value_counts().to_dict()

        # Text length statistics
        df['text_length'] = df['clean_text'].str.len()
        df['text_word_count'] = df['clean_text'].str.split().str.len()

        stats['text_length_stats'] = {
            'char_count': {
                'mean': float(df['text_length'].mean()),
                'median': float(df['text_length'].median()),
                'std': float(df['text_length'].std()),
                'min': int(df['text_length'].min()),
                'max': int(df['text_length'].max())
            },
            'word_count': {
                'mean': float(df['text_word_count'].mean()),
                'median': float(df['text_word_count'].median()),
                'std': float(df['text_word_count'].std()),
                'min': int(df['text_word_count'].min()),
                'max': int(df['text_word_count'].max())
            }
        }

        # Duplicate group statistics
        dup_groups = df[df['duplicate_group'] != ''].groupby('duplicate_group').size()
        stats['duplicate_groups'] = {
            'num_groups': len(dup_groups),
            'total_duplicates': int(dup_groups.sum()),
            'avg_group_size': float(dup_groups.mean()) if len(dup_groups) > 0 else 0,
            'max_group_size': int(dup_groups.max()) if len(dup_groups) > 0 else 0
        }

        # Date range
        df['collected_date'] = pd.to_datetime(df['collected_at']).dt.date
        stats['date_range'] = {
            'earliest': str(df['collected_date'].min()),
            'latest': str(df['collected_date'].max())
        }

        # Published date range (if available)
        if df['published_at'].notna().any():
            try:
                df['published_date'] = pd.to_datetime(df['published_at'], errors='coerce').dt.date
                stats['published_date_range'] = {
                    'earliest': str(df['published_date'].min()),
                    'latest': str(df['published_date'].max())
                }
            except:
                stats['published_date_range'] = 'Could not parse'

        # Language verification
        stats['language_check'] = {
            'all_hindi': (df['language'] == 'hi').all(),
            'non_hindi_count': int((df['language'] != 'hi').sum())
        }

        # Detect repeated templates (exact same text appearing multiple times)
        text_hashes = df['clean_text'].apply(lambda x: hashlib.md5(x.encode()).hexdigest())
        template_counts = text_hashes.value_counts()
        repeated_templates = template_counts[template_counts > 1]
        stats['repeated_templates'] = {
            'count': len(repeated_templates),
            'max_repetitions': int(repeated_templates.max()) if len(repeated_templates) > 0 else 0
        }

        # Suspiciously similar texts (high similarity)
        # Sample check for near-duplicates not caught by duplicate_group
        sample_texts = df.sample(min(1000, len(df)), random_state=self.random_seed)['clean_text'].tolist()
        similar_pairs = 0
        for i, text1 in enumerate(sample_texts):
            for text2 in sample_texts[i+1:]:
                # Quick similarity check using word overlap
                words1 = set(text1.lower().split())
                words2 = set(text2.lower().split())
                if len(words1) > 10 and len(words2) > 10:
                    overlap = len(words1 & words2) / len(words1 | words2)
                    if overlap > 0.8:
                        similar_pairs += 1
        stats['suspicious_similar_pairs'] = similar_pairs

        return stats

    def generate_report(self, stats: Dict[str, Any], report_path: str):
        """Generate markdown report"""
        report = f"""# Hindi Climate Stance Dataset - Quality Audit Report

**Generated:** {datetime.now().isoformat()}
**Audit Sample Fraction:** {self.sample_fraction * 100:.0f}%
**Random Seed:** {self.random_seed}

---

## 1. Dataset Overview

| Metric | Value |
|--------|-------|
| Total Records | {stats['total_records']:,} |
| Unique Sources | {stats['unique_sources']} |
| Unique Targets | {stats['unique_targets']} |
| Unique Queries | {stats['unique_queries']} |
| Date Range (Collected) | {stats['date_range']['earliest']} to {stats['date_range']['latest']} |

---

## 2. Label Distribution

### Overall
"""

        for label, count in stats['label_distribution'].items():
            pct = count / stats['total_records'] * 100
            report += f"- **{label}**: {count:,} ({pct:.1f}%)\n"

        report += "\n### By Target\n\n"
        report += "| Target | Pro | Anti | Neutral | Total |\n"
        report += "|--------|-----|------|---------|-------|\n"

        for target, labels in stats['label_by_target'].items():
            pro = labels.get('Pro', 0)
            anti = labels.get('Anti', 0)
            neutral = labels.get('Neutral', 0)
            total = pro + anti + neutral
            report += f"| {target} | {pro} | {anti} | {neutral} | {total} |\n"

        report += f"""

---

## 3. Source Distribution

### By Source Name
"""

        for source, count in stats['source_distribution'].items():
            pct = count / stats['total_records'] * 100
            report += f"- **{source}**: {count:,} ({pct:.1f}%)\n"

        report += "\n### By Source Type\n\n"
        for stype, count in stats['source_type_distribution'].items():
            pct = count / stats['total_records'] * 100
            report += f"- **{stype}**: {count:,} ({pct:.1f}%)\n"

        report += f"""

---

## 4. Confidence Statistics

| Statistic | Value |
|-----------|-------|
| Mean | {stats['confidence_stats']['mean']:.3f} |
| Median | {stats['confidence_stats']['median']:.3f} |
| Std Dev | {stats['confidence_stats']['std']:.3f} |
| Min | {stats['confidence_stats']['min']:.3f} |
| Max | {stats['confidence_stats']['max']:.3f} |

### Percentiles
"""

        for pct, val in stats['confidence_stats']['percentiles'].items():
            report += f"- **{pct}th**: {val:.3f}\n"

        report += "\n### Confidence Bins\n\n"
        for bin_range, count in stats['confidence_stats']['confidence_bins'].items():
            pct = count / stats['total_records'] * 100
            report += f"- **{bin_range}**: {count:,} ({pct:.1f}%)\n"

        report += f"""

---

## 5. Labeling Method Distribution

"""

        for method, count in stats['method_distribution'].items():
            pct = count / stats['total_records'] * 100
            report += f"- **{method}**: {count:,} ({pct:.1f}%)\n"

        report += f"""

---

## 6. Text Length Statistics

### Character Count
- Mean: {stats['text_length_stats']['char_count']['mean']:.0f}
- Median: {stats['text_length_stats']['char_count']['median']:.0f}
- Std: {stats['text_length_stats']['char_count']['std']:.0f}
- Range: {stats['text_length_stats']['char_count']['min']} - {stats['text_length_stats']['char_count']['max']}

### Word Count
- Mean: {stats['text_length_stats']['word_count']['mean']:.0f}
- Median: {stats['text_length_stats']['word_count']['median']:.0f}
- Std: {stats['text_length_stats']['word_count']['std']:.0f}
- Range: {stats['text_length_stats']['word_count']['min']} - {stats['text_length_stats']['word_count']['max']}

---

## 7. Duplicate Analysis

- Number of duplicate groups: {stats['duplicate_groups']['num_groups']}
- Total records in duplicate groups: {stats['duplicate_groups']['total_duplicates']}
- Average group size: {stats['duplicate_groups']['avg_group_size']:.1f}
- Maximum group size: {stats['duplicate_groups']['max_group_size']}

---

## 8. Quality Checks

### Language Verification
- All records marked as Hindi: {stats['language_check']['all_hindi']}
- Non-Hindi records: {stats['language_check']['non_hindi_count']}

### Repeated Templates
- Unique templates repeated: {stats['repeated_templates']['count']}
- Maximum repetitions of single template: {stats['repeated_templates']['max_repetitions']}

### Suspicious Similar Texts
- Similar pairs in sample (Jaccard > 0.8): {stats['suspicious_similar_pairs']}

---

## 9. Target Distribution

"""

        for target, count in stats['target_distribution'].items():
            pct = count / stats['total_records'] * 100
            report += f"- **{target}**: {count:,} ({pct:.1f}%)\n"

        report += """

---

## 10. Limitations & Notes

1. **Weak Supervision**: All labels are automatically generated. No human review has been performed.
2. **Confidence Threshold**: Records with confidence < 0.75 are flagged for manual review.
3. **Source Bias**: Distribution reflects source availability and query coverage, not real-world stance distribution.
4. **Language Detection**: Automated Devanagari script detection may miss code-mixed or romanized Hindi.
5. **Deduplication**: Near-duplicate detection uses SimHash with Hamming distance ≤ 3; some near-duplicates may remain.
6. **Target Relevance**: Rule-based target matching may misclassify some records' primary topic.
7. **Temporal Coverage**: Data collected from public sources over ~2 years; not a continuous stream.

---

## 11. Recommendations

1. **Human Audit**: Review the stratified sample in `data/audit/hindi_audit_sample.csv` before using as gold standard.
2. **Anti Class Augmentation**: If Anti examples < 200, run additional collection with skepticism queries.
3. **Confidence Calibration**: Consider calibrating confidence scores on a human-labeled validation set.
4. **Cross-lingual Evaluation**: Test model on Bengali data separately; do not assume Hindi model transfers directly.

---

*This audit was automatically generated. All labels are weakly supervised and require human verification for gold-standard use.*
"""

        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        logger.info(f"Generated audit report at {report_path}")

    def run_audit(self, input_path: str, sample_output: str, stats_output: str, report_output: str):
        """Run complete audit pipeline"""
        logger.info("Starting dataset audit...")

        # Load data
        df = self.load_labeled_data(input_path)
        logger.info(f"Loaded {len(df)} labeled records")

        # Create stratified sample
        sample_df = self.stratified_sample(df)

        # Create audit CSV
        self.create_audit_csv(sample_df, sample_output)

        # Calculate statistics
        stats = self.calculate_statistics(df)

        # Save statistics JSON
        Path(stats_output).parent.mkdir(parents=True, exist_ok=True)
        with open(stats_output, 'w', encoding='utf-8') as f:
            # Convert non-serializable objects
            def convert(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                if isinstance(obj, np.bool_):
                    return bool(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, pd.Timestamp):
                    return str(obj)
                if isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [convert(v) for v in obj]
                return obj

            json.dump(convert(stats), f, ensure_ascii=False, indent=2)

        # Generate report
        self.generate_report(stats, report_output)

        self.stats = stats
        return stats, sample_df

def main():
    auditor = HindiDatasetAuditor(sample_fraction=0.1, random_seed=42)
    stats, sample = auditor.run_audit(
        input_path='data/interim/hindi/hindi_labeled.jsonl',
        sample_output='data/audit/hindi_audit_sample.csv',
        stats_output='data/manifests/hindi_dataset_statistics.json',
        report_output='docs/HINDI_DATASET_REPORT.md'
    )

    print(f"\n=== Audit Summary ===")
    print(f"Total records: {stats['total_records']}")
    print(f"Label distribution: {stats['label_distribution']}")
    print(f"Mean confidence: {stats['confidence_stats']['mean']:.3f}")
    print(f"Sample size: {len(sample)}")
    print(f"Report saved to: docs/HINDI_DATASET_REPORT.md")

if __name__ == '__main__':
    main()