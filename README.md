# Multilingual Climate Stance Classification (Hindi + Bengali)

Complete pipeline for training, deploying, and running inference on a multilingual stance classifier for Hindi and Bengali climate/environment text.

## Project Structure

```
NLP_Project/
├── src/
│   ├── train_stance_model.py      # Train multilingual model (Hindi + Bengali/Dhoroni)
│   ├── api_server.py              # FastAPI server for local deployment
│   ├── generate_predictions.py    # Generate predictions for evaluation CSV
│   ├── collect_hindi_climate_data.py
│   ├── clean_hindi_dataset.py
│   ├── weak_label_hindi_stance.py
│   ├── export_hindi_training_data.py
│   └── test_hindi_dataset.py
├── data/
│   ├── processed/                 # Hindi training data (CSV)
│   ├── bengali/                   # Bengali data (optional)
│   ├── evaluation/                # Put input.csv here
│   └── predictions/               # Output predictions
├── models/
│   └── stance_classifier/         # Trained model
├── requirements.txt
└── README.md
```

## Installation

```bash
cd NLP_Project
pip install -r requirements.txt
```

## Step 1: Train the Model

The model is trained on your Hindi dataset + Dhoroni Bengali dataset (or synthetic Bengali data if Dhoroni is not available locally).

```bash
python src/train_stance_model.py \
    --hindi_data data/processed/hindi_stance_weakly_supervised.csv \
    --bengali_data data/bengali/dhoroni.csv \  # Optional, if you have it locally
    --model_name xlm-roberta-base \
    --output_dir models/stance_classifier \
    --epochs 3 \
    --batch_size 16
```

**Note:** If `--bengali_data` is not provided, it will attempt to load Dhoroni from Hugging Face Hub, or create synthetic Bengali samples for demonstration.

## Step 2: Start the API Server (Local Deployment)

```bash
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
```

The API will be available at:
- **API Docs (Swagger UI):** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **Single Prediction:** POST http://localhost:8000/predict
- **Batch Prediction:** POST http://localhost:8000/batch_predict
- **CSV Prediction:** POST http://localhost:8000/predict_csv

### Example API Usage

```bash
# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "जलवायु परिवर्तन एक गंभीर समस्या है"}'

# CSV prediction (generates output_group1.csv)
curl -X POST "http://localhost:8000/predict_csv" \
  -F "file=@data/evaluation/input.csv" \
  -F "group_id=group1"
```

## Step 3: Generate Predictions for Evaluation Dataset

Place your `input.csv` (with columns: `Id`, `text`) in `data/evaluation/`, then run:

```bash
python src/generate_predictions.py \
    --input data/evaluation/input.csv \
    --group_id your_group_id \
    --model_dir models/stance_classifier
```

This creates `data/predictions/output_<group_id>.csv` with columns: `Id`, `label`

### Expected Input Format (input.csv)
```csv
Id,text
HIN_0001,"जलवायु परिवर्तन एक गंभीर समस्या है"
BEN_0001,"জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা"
...
```

### Expected Output Format (output_group1.csv)
```csv
Id,label
HIN_0001,Pro
BEN_0001,Pro
...
```

## Running Tests

```bash
python src/test_hindi_dataset.py
```

## Model Details

- **Architecture:** XLM-RoBERTa-base (multilingual, supports 100+ languages including Hindi & Bengali)
- **Labels:** Anti (0), Neutral (1), Pro (2)
- **Max Sequence Length:** 256 tokens
- **Training Data:** Your Hindi dataset (~1200 samples) + Dhoroni Bengali dataset / synthetic Bengali

## Notes for Submission

1. **Group ID:** Replace `group1` with your actual group ID in the inference command
2. **Input CSV:** Ensure your `input.csv` has exactly 1000 rows (500 Hindi + 500 Bengali) with columns `Id` and `text`
3. **Output CSV:** The generated `output_<group_id>.csv` will have the exact same IDs in the same order

---

## Deploy to Vercel + Hugging Face Space (Free, $0/month)

The model (1.1 GB) cannot run on Vercel functions (50 MB limit), so we use:

| Piece | Platform | Cost |
|-------|----------|------|
| Frontend + proxy | **Vercel** (Hobby) | Free |
| Model API | **Hugging Face Space** (Docker, CPU) | Free |

### Quick start

```bash
# 1. Push model to HF Hub (one-time, ~1.1 GB)
pip install -U huggingface_hub
huggingface-cli login
huggingface-cli repo create stance-classifier-balanced --type model
huggingface-cli upload <your-username>/stance-classifier-balanced \
    models/stance_classifier_balanced/ \
    --repo-type=model --exclude "checkpoint-*/*"

# 2. Create HF Space (Docker SDK)
#    https://huggingface.co/new-space → name: stance-classifier-api → Docker
#    Upload hf-space/app.py, hf-space/requirements.txt, hf-space/README.md
#    In app.py: update MODEL_REPO_ID to <your-username>/stance-classifier-balanced

# 3. Deploy to Vercel
npm i -g vercel
cd NLP_Project
vercel --prod
# Follow prompts

# 4. Wire them together (Vercel env var)
vercel env add MODEL_API_URL production
# → https://<your-username>-stance-classifier-api.hf.space
vercel --prod
```

Open your `https://<project>.vercel.app` — the status dot should go green.

**Full guide with troubleshooting:** [DEPLOY.md](DEPLOY.md)

### Alternative backends

If you prefer one URL instead of the split, deploy the Docker image to:
- **Render** (via `render.yaml` blueprint)
- **Fly.io** (via `fly.toml` — needs `fly scale memory 1024`)

Then set Vercel's `MODEL_API_URL` to that backend URL.