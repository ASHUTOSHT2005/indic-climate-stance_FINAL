# Deployment Guide — Vercel + Hugging Face Space

## Architecture

```
┌──────────────────────┐         ┌──────────────────────────┐
│  Vercel (FREE)       │  HTTPS  │  Hugging Face Space (FREE)│
│  your-app.vercel.app │────────►│  <user>-<space>.hf.space  │
│  ├─ frontend/ (static)│  proxy │  ├─ FastAPI (hf-space/app)│
│  └─ /api/* serverless │  /api/*│  └─ 1.1 GB XLM-R model    │
│     proxy functions   │        │     (CPU, 16 GB RAM)      │
└──────────────────────┘         └──────────────────────────┘
```

**Why split it?** The model is 1.1 GB — Vercel limits serverless functions to
50 MB. So Vercel serves the UI and tiny proxy functions in `api/`, and the
free Hugging Face Space (Docker SDK, 2 vCPU / 16 GB RAM) actually runs the
model. Total cost: **$0**.

The frontend (`frontend/index.html`) auto-detects where it's running:
- `localhost` / `file://` → talks to `http://localhost:8000` (local FastAPI)
- deployed (e.g. `*.vercel.app`) → talks to same-origin `/api/*` proxy functions

---

## One-time setup

### Step 1 — Push the model to the Hugging Face Hub

The Space downloads the fine-tuned model from the Hub, so it needs to exist
there first.

```bash
pip install -U huggingface_hub
huggingface-cli login          # paste a token from hf.co/settings/tokens (write access)

# Create the repo and upload ONLY the model files (not the checkpoints/ subdirs)
huggingface-cli repo create stance-classifier-balanced --type model
huggingface-cli upload <your-username>/stance-classifier-balanced \
    models/stance_classifier_balanced/ \
    --repo-type=model \
    --exclude "checkpoint-*/*"
```

> ⚠️ The upload is ~1.1 GB — takes a few minutes.

### Step 2 — Create the Hugging Face Space (runs the model)

1. Go to https://huggingface.co/new-space
2. Name: `stance-classifier-api` → SDK: **Docker** (Blank template) → Public (free CPU)
3. Upload the three files from `hf-space/` into the Space repo:
   `app.py`, `requirements.txt`, `README.md` (the one with `sdk: docker`)
4. **Important:** in the Space's `app.py`, make sure this line matches your
   Hub username from Step 1:
   ```python
   MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "<your-username>/stance-classifier-balanced")
   ```
   (You can also set it as a Space secret named `MODEL_REPO_ID` instead of editing the file.)
5. Wait for the Space to build (~5 min first time, it installs torch).
6. Verify it works:
   ```bash
   curl https://<your-username>-stance-classifier-api.hf.space/health
   # → {"status":"healthy","model_loaded":true,"device":"cpu"}
   ```

> 📝 **Alternative (bake model into the image):** `hf-space/Dockerfile` copies
> `models/stance_classifier_balanced/` straight into the Docker image, so you
> can instead push the whole repo as a Space and skip the Hub upload in
> Step 1. The Hub route above is recommended — image rebuilds stay fast.

### Step 3 — Deploy the frontend + proxy to Vercel

```bash
npm i -g vercel
cd /Users/ashutosh/NLP_Project
vercel login
vercel --prod
# When prompted:
#   Set up and deploy?  Y
#   Link to existing project?  N
#   Project name:  stance-classifier        (anything you like)
#   Directory:     ./                       (keep — vercel.json controls it)
```

### Step 4 — Point Vercel's proxy at your Space

```bash
# CLI way:
vercel env add MODEL_API_URL production
# paste: https://<your-username>-stance-classifier-api.hf.space

# …or Dashboard: Project → Settings → Environment Variables →
#   MODEL_API_URL = https://<your-username>-stance-classifier-api.hf.space
```

Then redeploy so the env var takes effect:

```bash
vercel --prod
```

### Step 5 — Test the deployed app

```bash
curl https://<your-project>.vercel.app/api/health
# → {"status":"healthy","model_loaded":true,"device":"cpu"}

curl -X POST https://<your-project>.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "जलवायु परिवर्तन गंभीर समस्या है"}'

curl -X POST https://<your-project>.vercel.app/api/predict_csv \
  -F "file=@data/evaluation/input.csv" \
  -F "group_id=test"
```

Open `https://<your-project>.vercel.app` — the status dot should go green.

---

## What got changed/added for Vercel

| File | Purpose |
|------|---------|
| `api/[[...path]].js` | Vercel serverless catch-all: forwards `/api/*` → `MODEL_API_URL/*` |
| `vercel.json` | Static frontend + `/api` functions; SPA rewrite now excludes `/api/*` |
| `frontend/index.html` | `API_BASE` auto-resolves: localhost → `:8000`, deployed → `/api` |
| `.vercelignore` | Only `frontend/` + `api/` get uploaded to Vercel |
| `hf-space/app.py` | Self-contained FastAPI for the Space (downloads model from Hub, no disk writes, returns CSV inline) |
| `hf-space/Dockerfile` | Space image (python 3.11, port 7860) |
| `hf-space/requirements.txt` | Inference-only deps |
| `hf-space/README.md` | Space metadata (`sdk: docker`, `app_port: 7860`) |

---

## Local development (unchanged)

```bash
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
# then open frontend/index.html in a browser (it auto-detects localhost)
```

---

## Alternative backends (unchanged from before)

- **Render:** `render.yaml` blueprint (Docker) — recommended if you want a
  single URL and no Space. Free tier sleeps after 15 min inactivity.
- **Fly.io:** `fly.toml` — needs `fly scale memory 1024`.
- In those cases set Vercel's `MODEL_API_URL` to the Render/Fly URL instead —
  the proxy functions work with any backend.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `/api/health` returns 503 "Backend not configured" | Set `MODEL_API_URL` env var in Vercel, redeploy |
| 502 "Cannot reach the model backend" | Space is sleeping (free Spaces sleep after 48 h inactivity) or still building — open the Space URL once, retry |
| 504 timeout on first request | Cold start: model download+load takes 1–3 min after a sleep. Subsequent requests are fast (~1–2 s). Keep the Space "pinned" or use a paid persistent Space to avoid it |
| CORS errors | Shouldn't happen — proxy is same-origin and the Space allows `*` |
| CSV upload fails with large file | Vercel request body limit is 4.5 MB; the model backend handles any size, so split very large CSVs |
| Model not found in Space | Check `MODEL_REPO_ID` matches Step 1's Hub repo, and the repo isn't private (private needs a Space secret `HF_TOKEN`) |

---

## Costs

| Piece | Free tier | Notes |
|-------|-----------|-------|
| Vercel (frontend + proxies) | ✅ Hobby | 100 GB bandwidth/mo, unlimited static |
| HF Space (model, CPU) | ✅ Free | 2 vCPU / 16 GB RAM, sleeps after 48 h idle |
| HF Hub (model storage) | ✅ Free | Public repos, unlimited |

**Total: $0/month.** Optional $9/mo Spaces upgrade keeps the model always-on
(no cold starts) and lets the Space be private.
