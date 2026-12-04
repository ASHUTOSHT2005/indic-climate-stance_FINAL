"""Optional media-outlet-level stance aggregation over multiple sampled articles."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.data.label_mapping import CANONICAL_LABELS
from src.models.predict import HindiStancePredictor


def analyze_media_outlet(
    articles: List[str],
    predictor: HindiStancePredictor,
    outlet_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Aggregate article-level predictions across multiple articles from a single news outlet.

    Important methodological safeguard:
    Never assigns a definitive editorial bias label from a single article; always reports
    empirical percentages across sampled articles with an explicit estimation disclaimer.
    """
    clean_articles = [a for a in articles if a and str(a).strip()]
    if not clean_articles:
        raise ValueError("At least one non-empty article is required for media-level analysis.")

    predictions = [predictor.predict(art) for art in clean_articles]
    total = len(predictions)
    counts = {lbl: 0 for lbl in CANONICAL_LABELS}
    for pred in predictions:
        counts[pred["predicted_stance"]] += 1

    percentages = {lbl: round((counts[lbl] / total) * 100.0, 2) for lbl in CANONICAL_LABELS}
    low_conf_count = sum(1 for p in predictions if p.get("uncertainty_warning"))

    sample_warning = None
    if total < 5:
        sample_warning = (
            f"Small sample size (n={total}). Do not infer editorial bias or label the outlet "
            "as pro- or anti-climate-change from a single or very small set of articles."
        )

    return {
        "outlet_name": outlet_name or "unspecified_outlet",
        "total_articles_analysed": total,
        "stance_counts": counts,
        "stance_percentages": percentages,
        "overall_stance_distribution": {
            lbl: {"count": counts[lbl], "percentage": percentages[lbl]} for lbl in CANONICAL_LABELS
        },
        "low_confidence_predictions": low_conf_count,
        "sample_size_warning": sample_warning,
        "disclaimer": (
            "These percentages reflect an automated model estimate over the sampled articles only, "
            "not definitive proof of the news outlet's editorial bias."
        ),
        "article_predictions": predictions,
    }
