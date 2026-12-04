"""Inference pipeline for Hindi climate change stance detection with grounded explanations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.label_mapping import CANONICAL_LABELS, ID2LABEL, map_label
from src.data.preprocess import normalize_devanagari_text, split_sentences_hindi
from src.utils.logging_config import load_config, resolve_path, setup_logging

logger = setup_logging("predict", "data/manifests/predict.log")


class HindiStancePredictor:
    """Loads a fine-tuned transformer stance classifier and generates grounded predictions."""

    def __init__(
        self,
        model_dir: str | Path,
        max_length: int = 128,
        low_confidence_threshold: float = 0.55,
        device: Optional[str] = None,
    ) -> None:
        self.model_dir = resolve_path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        self.max_length = max_length
        self.low_confidence_threshold = low_confidence_threshold
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
        self.model.eval()

        # Resolve id2label mapping cleanly, normalizing legacy Pro/Anti/Neutral to PRO/ANTI/NEUTRAL
        raw_id2label: Dict[int, str] = {}
        mapping_path = self.model_dir / "label_mapping.json"
        if mapping_path.exists():
            with open(mapping_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for k, v in data.get("id2label", {}).items():
                raw_id2label[int(k)] = map_label(v) or str(v).upper()
        elif getattr(self.model.config, "id2label", None):
            for k, v in self.model.config.id2label.items():
                raw_id2label[int(k)] = map_label(v) or str(v).upper()
        else:
            raw_id2label = dict(ID2LABEL)

        self.id2label = raw_id2label

    def _score_texts(self, texts: List[str]) -> List[Dict[str, float]]:
        """Run batched forward pass and return canonical class probabilities per text."""
        if not texts:
            return []
        enc = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        results: List[Dict[str, float]] = []
        for row in probs:
            class_probs = {lbl: 0.0 for lbl in CANONICAL_LABELS}
            for idx, p in enumerate(row):
                lbl = self.id2label.get(idx)
                if lbl in class_probs:
                    class_probs[lbl] = float(p)
            results.append(class_probs)
        return results

    def _build_explanation(
        self,
        normalized_text: str,
        predicted_stance: str,
        confidence: float,
        class_probs: Dict[str, float],
    ) -> Dict[str, Any]:
        """Identify supporting sentences directly from the article without fabricating evidence."""
        sentences = split_sentences_hindi(normalized_text)
        if not sentences:
            return {
                "explanation": "Model-generated explanation (not verified fact): No analyzable sentences found in input.",
                "evidence_sentences": [],
            }

        if len(sentences) == 1:
            evidence = [
                {
                    "sentence": sentences[0],
                    "predicted_sentence_stance": predicted_stance,
                    "support_probability": round(class_probs[predicted_stance], 4),
                }
            ]
            explanation = (
                f"Model-generated explanation (not verified fact): Single-segment text classified as "
                f"{predicted_stance} ({confidence:.1%} confidence) based on: \"{sentences[0]}\""
            )
            return {"explanation": explanation, "evidence_sentences": evidence}

        sent_probs = self._score_texts(sentences)
        scored = []
        opposing_quotes = []
        for sent, sp in zip(sentences, sent_probs):
            top_sent_lbl = max(sp, key=sp.get)
            scored.append(
                {
                    "sentence": sent,
                    "predicted_sentence_stance": top_sent_lbl,
                    "support_probability": round(sp[predicted_stance], 4),
                }
            )
            if top_sent_lbl != predicted_stance and sp[top_sent_lbl] >= 0.55:
                opposing_quotes.append(sent)

        scored.sort(key=lambda x: x["support_probability"], reverse=True)
        top_evidence = scored[: min(2, len(scored))]
        ev_snippets = "; ".join(
            f"\"{e['sentence']}\" (P({predicted_stance})={e['support_probability']:.2f})" for e in top_evidence
        )
        note = ""
        if opposing_quotes and predicted_stance != "ANTI":
            note = (
                " Note: The text also references contrasting/quoted statements that do not override "
                "the overall article-level stance."
            )
        explanation = (
            f"Model-generated explanation (not verified fact): Overall stance predicted as {predicted_stance} "
            f"({confidence:.1%} confidence). Highest-contributing sentence(s) from the input: {ev_snippets}.{note}"
        )
        return {"explanation": explanation, "evidence_sentences": top_evidence}

    def predict(self, text: str) -> Dict[str, Any]:
        """Predict stance for a single Hindi news article or text."""
        if not text or not str(text).strip():
            raise ValueError("Input text cannot be empty.")

        norm_text = normalize_devanagari_text(str(text), replace_urls=False)
        if not norm_text:
            raise ValueError("Input text contains no valid characters after normalization.")

        class_probs = self._score_texts([norm_text])[0]
        predicted_stance = max(class_probs, key=class_probs.get)
        confidence = float(class_probs[predicted_stance])

        sorted_probs = sorted(class_probs.values(), reverse=True)
        margin = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]

        uncertainty_warning: Optional[str] = None
        if confidence < self.low_confidence_threshold or margin < 0.15:
            uncertainty_warning = (
                f"Low confidence prediction (confidence={confidence:.2f}, top-2 margin={margin:.2f}). "
                "Human review recommended; article may contain mixed viewpoints, sarcasm, or neutral reporting of quotes."
            )

        exp_info = self._build_explanation(norm_text, predicted_stance, confidence, class_probs)

        return {
            "text": text,
            "predicted_stance": predicted_stance,
            "confidence": round(confidence, 4),
            "class_probabilities": {k: round(v, 4) for k, v in class_probs.items()},
            "explanation": exp_info["explanation"],
            "evidence_sentences": exp_info["evidence_sentences"],
            "uncertainty_warning": uncertainty_warning,
        }


def resolve_default_model_dir(config_path: str | None = None) -> Path:
    """Resolve active best model directory, falling back to legacy stance_classifier if needed."""
    cfg = load_config(config_path)
    active = resolve_path(cfg["inference"]["active_model_dir"])
    if active.exists() and (active / "config.json").exists():
        return active
    fallback = resolve_path(cfg["inference"]["fallback_model_dir"])
    if fallback.exists() and (fallback / "config.json").exists():
        return fallback
    raise FileNotFoundError(f"No trained model found at {active} or {fallback}")


def predict_article_stance(text: str, model_dir: str | Path | None = None, config_path: str | None = None) -> Dict[str, Any]:
    """Convenience function to predict stance for a single Hindi article."""
    cfg = load_config(config_path)
    resolved_dir = resolve_path(model_dir) if model_dir else resolve_default_model_dir(config_path)
    predictor = HindiStancePredictor(
        model_dir=resolved_dir,
        max_length=int(cfg["inference"]["max_length"]),
        low_confidence_threshold=float(cfg["inference"]["low_confidence_threshold"]),
    )
    return predictor.predict(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict climate change stance for a Hindi article.")
    parser.add_argument("--text", type=str, required=True, help="Hindi news article or text")
    parser.add_argument("--model_dir", type=str, default=None, help="Path to trained model directory")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    args = parser.parse_args()

    result = predict_article_stance(args.text, model_dir=args.model_dir, config_path=args.config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
