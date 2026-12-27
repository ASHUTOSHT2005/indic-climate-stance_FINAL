# Deploy a public demonstration

Use one Hugging Face Docker Space for the interface and API. This release replaces the previous split Vercel and Space setup. Vercel, Render and Fly configuration files from the old deployment are retired. Existing deployments are unchanged until you switch them over.

## Publish

1. Create a [Docker Space](https://huggingface.co/new-space) with a blank template, CPU hardware and a public name you control. Start privately if you want to run checks before making it public.
2. Extract the Space ZIP and upload its contents at the Space repository root. Keep the `frontend/` and `src/` subdirectories. Replace the template README and Dockerfile. The root README contains the required Space metadata.
3. Wait for the image to build and the startup log to confirm model loading. The public checkpoint is pinned in `src/inference.py`. It requires no token. Leave MODEL_DIR, MODEL_REPO_ID and MODEL_REVISION unset for the default checkpoint.
4. Open the app URL shown by the Space, check the “Model ready” status, run both languages, and download a small CSV. Run the smoke check below. Keep the experimental notice visible.

To create the same upload from a Git checkout, run the following at the repository root. The target must be a new or dedicated Space. Uploading to an existing Space may replace files of the same name.

```sh
git archive --format=zip -o space.zip HEAD README.md DEPLOY.md docs/research_paper.md Dockerfile .dockerignore requirements.txt frontend/index.html frontend/app.js src/__init__.py src/api_server.py src/inference.py
```

## Check a running service

```sh
python scripts/check_service.py https://YOUR-SPACE.hf.space
```

A first start downloads about 1.13 GB to an ephemeral cache. Sleeping instances may need to reload. The server fails startup when the checkpoint cannot load. Inspect the Space build and runtime logs if the app is unavailable.

For a compact or retrained checkpoint, upload the inference files only to a model repository you control. Set Space variables MODEL_REPO_ID and MODEL_REVISION to its owner/name and full 40-character commit hash. For private weights, store a read-only HF_TOKEN as a Space secret. Keep credentials out of the browser, source tree and Docker image. To roll back, restore the previous two variables or unset both to use the pinned default.

## Operating limits

- Run one server worker. Each worker loads its own model. Start with at least 4 GB RAM and measure actual peak memory for your traffic.
- POST /predict takes a JSON text field. POST /batch_predict accepts a texts array of 1–32 strings. Each text permits 1–2,000 characters and the model sees at most 256 tokens.
- POST /predict_csv accepts a multipart file of up to 1 MiB and 100 data rows. Use UTF-8, unique headers, and Id and text columns or specify id_column and text_column. Formula-like IDs are rejected. IDs remain strings in the CSV. Import them as text to preserve leading zeros in spreadsheet software.
- Requests have a 15-second body read deadline and up to 8 KiB of multipart overhead. Up to four POST requests are admitted and inference runs one request at a time. The process limits each observed client address to 20 POSTs per minute. Shared proxies can combine users into a single quota. Configure trusted proxy handling and edge rate limits for larger audiences. Avoid trusting arbitrary forwarded headers.
- The application does not persist submissions or output files. Hosting providers can keep infrastructure logs. Avoid personal or confidential text. Confirm your rights to publish the checkpoint and any accompanying materials.
- An unlabelled smoke check only verifies operation. Review the [evaluation limitations](docs/research_paper.md) before making performance claims.
