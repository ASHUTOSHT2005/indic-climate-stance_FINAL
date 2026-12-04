#!/usr/bin/env python3
"""
Hindi Dataset Cleaning and Deduplication Script
Validates Hindi language, cleans text, and removes duplicates.
"""

import os
import sys
import json
import logging
import hashlib
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, asdict
import pandas as pd
from collections import defaultdict
import difflib

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/manifests/cleaning.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class CleanRecord:
    """Cleaned record with all required fields"""
    id: str
    language: str
    source_type: str
    source_name: str
    source_url: str
    published_at: str
    collected_at: str
    query: str
    target: str
    title: str
    raw_text: str
    clean_text: str
    duplicate_group: str
    licence_or_terms_url: str

class HindiTextCleaner:
    def __init__(self):
        self.stats = {
            'raw_records': 0,
            'rejected_non_hindi': 0,
            'rejected_short': 0,
            'rejected_boilerplate': 0,
            'exact_duplicates': 0,
            'near_duplicates': 0,
            'retained': 0,
            'duplicate_groups': 0
        }
        self.seen_hashes: Dict[str, str] = {}  # hash -> record_id
        self.seen_urls: Dict[str, str] = {}    # normalized_url -> record_id
        self.near_dup_groups: Dict[str, List[str]] = defaultdict(list)

        # Boilerplate patterns to remove
        self.boilerplate_patterns = [
            r'(?i)follow us on',
            r'(?i)subscribe to',
            r'(?i)click here',
            r'(?i)read more',
            r'(?i)advertisement',
            r'(?i)sponsored content',
            r'(?i)related news',
            r'(?i)also read',
            r'(?i)अधिक पढ़ें',
            r'(?i)यहाँ क्लिक करें',
            r'(?i)संबंधित खबर',
            r'(?i)विज्ञापन',
            r'(?i)प्रायोजित',
            r'\|.*$',  # Remove everything after pipe (common in Indian news)
            r'•.*$',  # Bullet separators
            r'-\s*[A-Z][a-z]+\s*$',  # Author names at end
        ]

        # Hindi stopwords that are meaningful (negation, etc.) - KEEP these
        self.keep_words = {
            'नहीं', 'न', 'नहीं है', 'नहीं हैं', 'नहीं था', 'नहीं थे',
            'कभी नहीं', 'कदापि नहीं', 'बिल्कुल नहीं', 'पूर्णतः नहीं',
            'गलत', 'झूठ', 'भ्रामक', 'अफवाह', 'मिथ्या',
            'समर्थन', 'विरोध', 'खिलाफ', 'पक्ष में', 'हक में',
            'जरूरी', 'आवश्यक', 'महत्वपूर्ण', 'अनिवार्य',
            'संकट', 'आपातकाल', 'खतरा', 'खतरनाक', 'विनाशकारी'
        }

    def _normalize_unicode(self, text: str) -> str:
        """Apply Unicode normalization"""
        # NFC normalization for Devanagari
        text = unicodedata.normalize('NFC', text)
        # Replace various space characters with regular space
        text = re.sub(r'[   -​  　]', ' ', text)
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        return text

    def _remove_boilerplate(self, text: str) -> str:
        """Remove common boilerplate text"""
        for pattern in self.boilerplate_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)
        return text

    def _clean_whitespace(self, text: str) -> str:
        """Clean up whitespace while preserving paragraph structure"""
        # Replace multiple spaces with single space
        text = re.sub(r'[ \t]+', ' ', text)
        # Replace multiple newlines with double newline (paragraph break)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        # Trim each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(line for line in lines if line)
        return text.strip()

    def _preserve_meaningful_punctuation(self, text: str) -> str:
        """Preserve meaningful punctuation and hashtags"""
        # Keep: . ! ? , ; : - — ( ) [ ] " ' # @
        # Remove: other special chars
        text = re.sub(r'[^\w\sऀ-ॿ.!?,;:\-—\(\)\[\]"\'#@\/%₹]', ' ', text)
        return text

    def _has_sufficient_hindi(self, text: str, min_chars: int = 50) -> bool:
        """Check if text has sufficient Devanagari characters"""
        devanagari_chars = len(re.findall(r'[ऀ-ॿ]', text))
        total_alpha = len(re.findall(r'[\wऀ-ॿ]', text))

        if devanagari_chars < min_chars:
            return False

        # At least 30% Devanagari of alphanumeric chars
        if total_alpha > 0 and devanagari_chars / total_alpha < 0.3:
            return False

        return True

    def _is_too_short(self, text: str, min_words: int = 20) -> bool:
        """Check if text is too short"""
        words = text.split()
        return len(words) < min_words

    def _is_boilerplate_heavy(self, text: str, threshold: float = 0.5) -> bool:
        """Check if text is mostly boilerplate"""
        # Count meaningful vs boilerplate-like sentences
        sentences = re.split(r'[.!?।]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        # Need at least 2 sentences (more lenient for short news snippets)
        if len(sentences) < 2:
            return True

        boilerplate_count = 0
        for sent in sentences:
            sent_lower = sent.lower()
            if any(re.search(p, sent_lower) for p in self.boilerplate_patterns):
                boilerplate_count += 1

        return boilerplate_count / len(sentences) > threshold

    def _compute_text_hash(self, text: str) -> str:
        """Compute hash for exact duplicate detection"""
        # Normalize for hashing: lowercase, remove extra whitespace, remove punctuation
        normalized = re.sub(r'[\s\W_]+', '', text.lower())
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()

    def _compute_simhash(self, text: str, f: int = 64) -> int:
        """Compute SimHash for near-duplicate detection"""
        # Simple implementation using word shingles
        words = text.lower().split()
        if len(words) < 3:
            return 0

        shingles = [' '.join(words[i:i+3]) for i in range(len(words) - 2)]

        v = [0] * f
        for shingle in shingles:
            h = hashlib.md5(shingle.encode()).digest()
            for i in range(f):
                bit = (h[i // 8] >> (i % 8)) & 1
                if bit:
                    v[i] += 1
                else:
                    v[i] -= 1

        fingerprint = 0
        for i in range(f):
            if v[i] > 0:
                fingerprint |= (1 << i)
        return fingerprint

    def _hamming_distance(self, a: int, b: int) -> int:
        """Compute Hamming distance between two SimHashes"""
        return bin(a ^ b).count('1')

    def _find_near_duplicates(self, records: List[CleanRecord], threshold: int = 3) -> Dict[str, List[str]]:
        """Find near-duplicate groups using SimHash"""
        groups = defaultdict(list)
        fingerprints = {}

        # Compute fingerprints
        for record in records:
            fp = self._compute_simhash(record.clean_text)
            fingerprints[record.id] = fp

        # Group by similar fingerprints
        processed = set()
        group_id = 0

        for id1, fp1 in fingerprints.items():
            if id1 in processed:
                continue

            group = [id1]
            processed.add(id1)

            for id2, fp2 in fingerprints.items():
                if id2 in processed or id1 == id2:
                    continue

                dist = self._hamming_distance(fp1, fp2)
                if dist <= threshold:
                    group.append(id2)
                    processed.add(id2)

            if len(group) > 1:
                group_key = f"near_dup_{group_id}"
                for gid in group:
                    groups[group_key].append(gid)
                group_id += 1

        return groups

    def _normalize_url(self, url: str) -> str:
        """Normalize URL for deduplication"""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"
        if parsed.query:
            normalized += f"?{parsed.query}"
        return normalized

    def clean_record(self, raw: dict) -> Optional[CleanRecord]:
        """Clean a single raw record"""
        self.stats['raw_records'] += 1

        raw_text = raw.get('raw_text', '')
        title = raw.get('title', '')

        # Combine title and text for cleaning
        full_text = f"{title}\n\n{raw_text}" if title else raw_text

        # Step 1: Unicode normalization
        full_text = self._normalize_unicode(full_text)
        title = self._normalize_unicode(title)

        # Step 2: Remove boilerplate
        full_text = self._remove_boilerplate(full_text)

        # Step 3: Clean whitespace
        full_text = self._clean_whitespace(full_text)

        # Step 4: Preserve meaningful punctuation
        full_text = self._preserve_meaningful_punctuation(full_text)

        # Step 5: Validate Hindi content
        if not self._has_sufficient_hindi(full_text):
            self.stats['rejected_non_hindi'] += 1
            return None

        # Step 6: Check length
        if self._is_too_short(full_text):
            self.stats['rejected_short'] += 1
            return None

        # Step 7: Check boilerplate ratio
        if self._is_boilerplate_heavy(full_text):
            self.stats['rejected_boilerplate'] += 1
            return None

        # Step 8: Exact duplicate detection
        text_hash = self._compute_text_hash(full_text)
        if text_hash in self.seen_hashes:
            self.stats['exact_duplicates'] += 1
            # Return record but mark duplicate group
            duplicate_group = f"exact_{self.seen_hashes[text_hash]}"
        else:
            self.seen_hashes[text_hash] = raw['id']
            duplicate_group = ''

        # Step 9: URL duplicate detection
        norm_url = self._normalize_url(raw['source_url'])
        if norm_url in self.seen_urls:
            self.stats['exact_duplicates'] += 1
            duplicate_group = f"url_{self.seen_urls[norm_url]}"
        else:
            self.seen_urls[norm_url] = raw['id']
            if not duplicate_group:
                duplicate_group = ''

        # Create clean record
        clean_record = CleanRecord(
            id=raw['id'],
            language=raw['language'],
            source_type=raw['source_type'],
            source_name=raw['source_name'],
            source_url=raw['source_url'],
            published_at=raw['published_at'],
            collected_at=raw['collected_at'],
            query=raw['query'],
            target=raw['target'],
            title=title,
            raw_text=raw['raw_text'],  # Keep raw_text unchanged
            clean_text=full_text,
            duplicate_group=duplicate_group,
            licence_or_terms_url=raw['licence_or_terms_url']
        )

        return clean_record

    def process_all(self, input_path: str, output_path: str, manifest_path: str):
        """Process all raw records"""
        logger.info(f"Loading records from {input_path}")

        records = []
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))

        logger.info(f"Loaded {len(records)} raw records")

        # Clean each record
        cleaned_records = []
        for raw in records:
            cleaned = self.clean_record(raw)
            if cleaned:
                cleaned_records.append(cleaned)

        # Near-duplicate detection
        logger.info("Detecting near-duplicates...")
        near_dup_groups = self._find_near_duplicates(cleaned_records)

        # Assign near-duplicate groups
        for group_key, record_ids in near_dup_groups.items():
            self.stats['near_duplicates'] += len(record_ids) - 1  # Keep one per group
            self.stats['duplicate_groups'] += 1
            for rid in record_ids:
                for rec in cleaned_records:
                    if rec.id == rid:
                        if rec.duplicate_group:
                            rec.duplicate_group += f";{group_key}"
                        else:
                            rec.duplicate_group = group_key
                        break

        # Count retained (unique groups)
        unique_groups = set()
        for rec in cleaned_records:
            if rec.duplicate_group:
                # Take first group
                group = rec.duplicate_group.split(';')[0]
                unique_groups.add(group)
            else:
                unique_groups.add(rec.id)

        self.stats['retained'] = len(cleaned_records)

        # Save cleaned records
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            for rec in cleaned_records:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + '\n')

        # Save manifest
        manifest = {
            'cleaning_timestamp': datetime.now().isoformat(),
            'input_records': self.stats['raw_records'],
            'rejected_non_hindi': self.stats['rejected_non_hindi'],
            'rejected_short': self.stats['rejected_short'],
            'rejected_boilerplate': self.stats['rejected_boilerplate'],
            'exact_duplicates_removed': self.stats['exact_duplicates'],
            'near_duplicates_removed': self.stats['near_duplicates'],
            'duplicate_groups': self.stats['duplicate_groups'],
            'retained_records': self.stats['retained'],
            'unique_groups': len(unique_groups)
        }

        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)

        logger.info(f"Cleaning complete. Retained: {self.stats['retained']}")
        logger.info(f"Stats: {self.stats}")

        return cleaned_records

def main():
    cleaner = HindiTextCleaner()
    records = cleaner.process_all(
        input_path='data/raw/hindi/hindi_raw_candidates.jsonl',
        output_path='data/interim/hindi/hindi_candidates_clean.jsonl',
        manifest_path='data/manifests/hindi_cleaning_manifest.json'
    )

    print(f"\n=== Cleaning Summary ===")
    for key, value in cleaner.stats.items():
        print(f"  {key}: {value}")

if __name__ == '__main__':
    main()