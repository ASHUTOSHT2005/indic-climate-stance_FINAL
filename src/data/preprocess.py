"""Hindi & multilingual NLP text preprocessing for climate stance detection.

Design principles:
- Unicode NFC normalization for Devanagari (handles composite matras/nukta consistently).
- Zero-width and invisible control character removal while preserving Devanagari joiners only when needed.
- Preserves negations (नहीं, न, मत, कोई नहीं, etc.) — NO aggressive stopword removal.
- Preserves meaningful punctuation (?, !, ।, ॥, quotes, commas, hyphens) which signal stance/questions/quotes.
- Preserves English words embedded in Hindi articles/comments (code-mixing).
- Normalizes URLs and @mentions cleanly without stripping sentence meaning.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Dict, Iterable, List, Set


DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
ZERO_WIDTH_RE = re.compile(r"[\u200B\u200E\u200F\uFEFF\u00AD]")
WHITESPACE_CHARS_RE = re.compile(r"[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]")
MULTI_SPACE_RE = re.compile(r"[ \t]+")
MULTI_NEWLINE_RE = re.compile(r"\n\s*\n+")
REPEAT_PUNCT_RE = re.compile(r"([!?।.,])\1{2,}")

# Standard Devanagari nukta decompositions -> canonical NFC precomposed chars where applicable
DEVA_NUKTA_NORM = {
    "\u0915\u093C": "\u0958",  # क़
    "\u0916\u093C": "\u0959",  # ख़
    "\u0917\u093C": "\u095A",  # ग़
    "\u091C\u093C": "\u095B",  # ज़
    "\u0921\u093C": "\u095C",  # ड़
    "\u0922\u093C": "\u095D",  # ढ़
    "\u092B\u093C": "\u095E",  # फ़
    "\u092F\u093C": "\u095F",  # य़
}

# Critical Hindi negation & epistemic stance tokens that must NEVER be removed
PRESERVED_NEGATION_WORDS: Set[str] = {
    "नहीं", "नहिं", "न", "ना", "मत", "कदापि", "कभी", "बिल्कुल",
    "कोई", "बिना", "बगैर", "सिवाय", "नकारा", "खारिज", "अस्वीकार",
    "गलत", "झूठ", "झूठा", "ढकोसला", "अफवाह", "अफ़वाह", "भ्रामक", "मिथ्या",
    "not", "no", "never", "neither", "nor", "false", "hoax", "fake",
}


def normalize_devanagari_text(text: str, replace_urls: bool = True, replace_mentions: bool = False) -> str:
    """Clean and normalize Hindi/Devanagari (and code-mixed English) text without removing negations or punctuation."""
    if text is None:
        return ""
    s = str(text)
    if not s or s.lower() == "nan":
        return ""

    # 1. Remove zero-width non-printing artifacts (keep ZWJ/ZWNJ inside conjuncts only if needed; normalize others)
    s = ZERO_WIDTH_RE.sub("", s)
    s = WHITESPACE_CHARS_RE.sub(" ", s)

    # 2. Unicode NFC normalization + canonical nukta forms
    s = unicodedata.normalize("NFC", s)
    for decomposed, composed in DEVA_NUKTA_NORM.items():
        s = s.replace(decomposed, composed)
    s = unicodedata.normalize("NFC", s)

    # 3. Normalize line endings
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # 4. Normalize URLs/mentions gently if requested (preserves context)
    if replace_urls:
        s = URL_RE.sub(" URL ", s)
    if replace_mentions:
        s = MENTION_RE.sub(" @user ", s)

    # 5. Collapse excessive repeated punctuation (e.g., "!!!!" -> "!!") while preserving meaningful punctuation
    s = REPEAT_PUNCT_RE.sub(r"\1\1", s)

    # 6. Normalize spacing while keeping Devanagari, English, numbers, emojis, and meaningful punctuation
    s = MULTI_SPACE_RE.sub(" ", s)
    s = MULTI_NEWLINE_RE.sub("\n", s)
    lines = [line.strip() for line in s.split("\n")]
    s = "\n".join(line for line in lines if line)
    return s.strip()


def detect_script(text: str) -> str:
    """Detect primary writing script of a text: devanagari, bengali, latin, mixed, or other."""
    if not text:
        return "other"
    deva = len(DEVANAGARI_RE.findall(text))
    beng = len(BENGALI_RE.findall(text))
    lat = len(LATIN_RE.findall(text))
    total = deva + beng + lat
    if total == 0:
        return "other"
    if deva / total >= 0.80:
        return "devanagari"
    if beng / total >= 0.80:
        return "bengali"
    if lat / total >= 0.80:
        return "latin"
    return "mixed"


def exact_dedup_key(text: str) -> str:
    """Normalized hash key for exact duplicate detection (case-insensitive on Latin, whitespace-normalized)."""
    norm = normalize_devanagari_text(text)
    norm = re.sub(r"\s+", " ", norm).strip().lower()
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


def char_ngrams(text: str, n: int = 4) -> Set[str]:
    """Generate character n-grams for near-duplicate Jaccard checks."""
    s = re.sub(r"\s+", " ", text.lower()).strip()
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    """Compute Jaccard similarity between two n-gram sets."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def split_sentences_hindi(text: str) -> List[str]:
    """Split Hindi/mixed news text into sentences using danda (।/॥) and standard punctuation."""
    s = normalize_devanagari_text(text)
    if not s:
        return []
    parts = re.split(r"(?<=[।॥.!?])\s+|\n+", s)
    return [p.strip() for p in parts if p and p.strip()]
