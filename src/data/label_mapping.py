"""Label normalization and semantic mapping for climate change stance detection."""

from __future__ import annotations

from typing import Dict, Optional


CANONICAL_LABELS = ("PRO", "ANTI", "NEUTRAL")

LABEL2ID: Dict[str, int] = {
    "ANTI": 0,
    "NEUTRAL": 1,
    "PRO": 2,
}

ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}

# Mapping from canonical labels to legacy title-case API labels
CANONICAL_TO_LEGACY: Dict[str, str] = {
    "PRO": "Pro",
    "ANTI": "Anti",
    "NEUTRAL": "Neutral",
}

INDIC_CLIMATE_STANCE_MAP: Dict[str, str] = {
    "favour": "PRO",
    "favor": "PRO",
    "pro": "PRO",
    "against": "ANTI",
    "anti": "ANTI",
    "none": "NEUTRAL",
    "neutral": "NEUTRAL",
}

GWSTANCE_MAP: Dict[str, str] = {
    "agree": "PRO",
    "agrees": "PRO",
    "disagree": "ANTI",
    "disagrees": "ANTI",
    "neutral": "NEUTRAL",
}

LEGACY_MAP: Dict[str, str] = {
    "pro": "PRO",
    "anti": "ANTI",
    "neutral": "NEUTRAL",
}


def map_label(raw_label: object, source: str = "auto") -> Optional[str]:
    """
    Map an original dataset label into canonical {PRO, ANTI, NEUTRAL}.

    Returns None when the label cannot be mapped cleanly (never invents labels).
    """
    if raw_label is None:
        return None
    key = str(raw_label).strip().lower()
    if not key or key == "nan":
        return None

    source_l = source.lower()
    if source_l in ("indic", "indic_climate_stance"):
        return INDIC_CLIMATE_STANCE_MAP.get(key)
    if source_l in ("gwstance", "gwsd"):
        return GWSTANCE_MAP.get(key)
    if source_l in ("legacy", "hindi_weak"):
        return LEGACY_MAP.get(key)

    # Auto lookup across known compatible schemes
    for mapping in (INDIC_CLIMATE_STANCE_MAP, GWSTANCE_MAP, LEGACY_MAP):
        if key in mapping:
            return mapping[key]
    return None
