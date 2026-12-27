---
title: Indic Climate Stance
emoji: 🌱
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
---

# Indic Climate Stance

Experimental Hindi and Bengali climate stance classification. A single FastAPI service serves the browser interface, CSV downloads and CPU predictions. See [deployment instructions](DEPLOY.md) and [evaluation limitations](docs/research_paper.md).

The service downloads [the pinned XLM-R checkpoint](https://huggingface.co/Ashutosht376/stance-classifier-balanced/tree/fc77f49e7cb36dcfbdff3b37f2a25a0df3f53169) on first start. Use a trusted local directory via `MODEL_DIR` for offline operation. The model has no independently verified accuracy. Avoid sensitive data and consequential decisions.

## Run with Docker

Use Linux x86-64 containers.

```sh
docker build -t indic-stance .
docker run --rm -p 127.0.0.1:7860:7860 indic-stance
```

Open http://localhost:7860 when startup finishes. The first start downloads approximately 1.13 GB. The interface and API share an origin. Do not open the HTML file directly.

## Development

Use Python 3.12 on Linux x86-64. The pinned CPU wheel is platform-specific.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-training.txt pytest httpx
python -m pytest -q tests
uvicorn src.api_server:app --port 7860
```

## Training

The supported bilingual trainer requires separate genuine labelled files in both languages. Supply CSV columns `clean_text,label` or `text,stance`. Use Anti, Neutral and Pro. Include common group IDs across translations and source articles. Keep the independent test set separate. The checked-in Hindi examples are for pipeline checks only. No automatic synthetic Bengali fallback is used.

```sh
python -m src.export_hindi_training_data
python -m src.train_stance_model --hindi_data path/to/hi_train.csv --bengali_data path/to/bn_train.csv --output_dir models/stance_classifier_balanced
MODEL_DIR=models/stance_classifier_balanced uvicorn src.api_server:app --port 7860
```

The trainer creates grouped validation splits from the supplied training pool and applies optional oversampling only afterward. Do not pass a full corpus containing held-out test rows. Install compatible PEFT separately for optional LoRA training. The older research experiments under src/models and collection utilities have additional dependencies and are outside the web service.

## Smaller checkpoint

```sh
python scripts/compact_model.py models/compact
MODEL_DIR=models/compact uvicorn src.api_server:app --port 7860
```

The converter creates a new directory, stores weights as FP16 and compares predictions on distinct fixture texts. CPU computation uses FP32. This reduces download size but does not halve steady-state model memory. A label change or score drift above 0.01 fails the check. Passing this check does not establish classifier accuracy.
