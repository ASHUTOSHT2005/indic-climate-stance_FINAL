"""Single-origin web app and bounded inference API."""

import asyncio
import base64
import csv
import io
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.datastructures import UploadFile

from .inference import Classifier

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
MAX_BYTES = 1024 * 1024
Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
logger = logging.getLogger(__name__)


class Single(BaseModel):
    text: Text


class Batch(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=32)


class Guard:
    """Cap request size before parsing JSON or multipart, including chunked bodies."""

    def __init__(self, app):
        self.app = app
        self.clients = {}
        self.slots = asyncio.Semaphore(4)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        async def reject(code, message):
            await JSONResponse({"detail": message}, status_code=code)(
                scope, receive, send
            )

        ip = (scope.get("client") or ("unknown",))[0]
        now = time.monotonic()
        if len(self.clients) >= 4096:
            self.clients = {k: v for k, v in self.clients.items() if now - v[0] < 60}
        if len(self.clients) >= 4096 and ip not in self.clients:
            return await reject(429, "Too many clients. Retry in a minute.")
        start, count = self.clients.get(ip, (now, 0))
        if now - start >= 60:
            start, count = now, 0
        if count >= 20:
            return await reject(429, "Rate limit reached. Retry in a minute.")
        self.clients[ip] = (start, count + 1)
        if self.slots.locked():
            return await reject(503, "Server busy. Try again shortly.")
        async with self.slots:
            body = bytearray()
            try:
                async with asyncio.timeout(15):
                    while True:
                        chunk = await receive()
                        if chunk["type"] == "http.disconnect":
                            return
                        if len(body) + len(chunk["body"]) > MAX_BYTES + 8192:
                            return await reject(413, "Request too large.")
                        body.extend(chunk["body"])
                        if not chunk.get("more_body"):
                            break
            except TimeoutError:
                return await reject(408, "Upload timed out.")

            async def replay():
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, replay, send)


def parse_csv(content, id_col, text_col):
    try:
        reader = csv.reader(
            io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True
        )
        header = next(reader, [])
        if (
            id_col == text_col
            or id_col not in header
            or text_col not in header
            or len(header) != len(set(header))
            or len(header) > 64
        ):
            raise HTTPException(
                400, "Select two distinct columns in a CSV with unique headers."
            )
        ids, texts = [], []
        i, j = header.index(id_col), header.index(text_col)
        for row in reader:
            if not row:
                continue
            if len(ids) >= 100:
                raise HTTPException(413, "Maximum 100 rows per CSV.")
            if len(row) != len(header) or not 1 <= len(row[j].strip()) <= 2000:
                raise HTTPException(
                    400, f"Invalid row or text length on line {reader.line_num}."
                )
            key = row[i].strip()
            if (
                not 1 <= len(key) <= 128
                or key.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠"))
                or not key.isprintable()
            ):
                raise HTTPException(
                    400, f"Invalid or spreadsheet-unsafe ID on line {reader.line_num}."
                )
            ids.append(key)
            texts.append(row[j].strip())
        if not texts:
            raise HTTPException(400, "CSV contains no data rows.")
        return ids, texts
    except (UnicodeError, csv.Error):
        raise HTTPException(400, "Upload a valid UTF-8 CSV.") from None


def create_app(loader=Classifier):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = await asyncio.to_thread(loader)
        try:
            yield
        finally:
            app.state.model = None

    app = FastAPI(title="Indic Climate Stance", lifespan=lifespan)
    app.state.model = None
    app.add_middleware(Guard)
    lock = asyncio.Lock()

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(
            {"detail": "Use 1–2000 characters per text and 1–32 texts per batch."}, 422
        )

    @app.get("/")
    async def home():
        return FileResponse(
            FRONTEND / "index.html",
            headers={
                "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; object-src 'none'; base-uri 'none'; form-action 'self'",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/app.js")
    async def script():
        return FileResponse(FRONTEND / "app.js", media_type="text/javascript")

    @app.get("/health")
    async def health():
        ready = app.state.model is not None
        return JSONResponse(
            {
                "status": "healthy" if ready else "unavailable",
                "model_loaded": ready,
                "device": "cpu",
            },
            200 if ready else 503,
        )

    async def classify(texts):
        if app.state.model is None:
            raise HTTPException(503, "Model unavailable.")
        unique = list(dict.fromkeys(texts))
        async with lock:
            try:
                rows = await asyncio.to_thread(app.state.model, unique)
                mapping = dict(zip(unique, rows, strict=True))
                return [mapping[t] for t in texts]
            except Exception:
                logger.exception("Inference failed")
                raise HTTPException(500, "Prediction failed.") from None

    @app.post("/predict")
    async def predict(data: Single):
        return (await classify([data.text]))[0]

    @app.post("/batch_predict")
    async def batch_predict(data: Batch):
        return {"predictions": await classify(data.texts)}

    @app.post("/predict_csv")
    async def predict_csv(request: Request):
        async with request.form(max_files=1, max_fields=3, max_part_size=512) as form:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(400, "Select a CSV file.")
            group = form.get("group_id", "group1")
            if not re.fullmatch("[A-Za-z0-9_-]{1,48}", group):
                raise HTTPException(
                    400,
                    "Use 1–48 letters, digits, underscores or hyphens for group ID.",
                )
            content = await upload.read(MAX_BYTES + 1)
            if len(content) > MAX_BYTES:
                raise HTTPException(413, "CSV exceeds 1 MiB.")
            ids, texts = parse_csv(
                content, form.get("id_column", "Id"), form.get("text_column", "text")
            )
        predictions = await classify(texts)
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["Id", "label"])
        preview, counts = [], {}
        for key, pred in zip(ids, predictions, strict=True):
            label = pred["label"]
            writer.writerow([key, label])
            counts[label] = counts.get(label, 0) + 1
            if len(preview) < 10:
                preview.append({"Id": key, "label": label})
        return {
            "status": "success",
            "output_filename": f"output_{group}.csv",
            "total_predictions": len(ids),
            "label_distribution": counts,
            "preview": preview,
            "csv_download": "data:text/csv;base64,"
            + base64.b64encode(stream.getvalue().encode()).decode(),
        }

    return app


app = create_app()
