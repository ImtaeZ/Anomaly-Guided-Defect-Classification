"""FastAPI server for the ONNX-backed pill defect inspection demo."""

from contextlib import asynccontextmanager
from io import BytesIO
import logging
import math
import os
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.inference import OnnxPillInspector

LOGGER = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = BASE_DIR.parent
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", DEPLOY_DIR / "artifacts"))
STATIC_DIR = BASE_DIR / "static"
PRESETS_DIR = STATIC_DIR / "presets"

MAX_FRAME_BYTES = 6 * 1024 * 1024
MAX_FRAME_PIXELS = 4096 * 4096
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/webp"}

inspector: OnnxPillInspector | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global inspector
    threads = int(os.getenv("ORT_INTRA_OP_THREADS", "2"))
    LOGGER.info("Loading ONNX Runtime & FAISS artifacts from %s", ARTIFACTS_DIR)
    inspector = OnnxPillInspector(ARTIFACTS_DIR, intra_op_threads=threads)
    yield
    inspector = None


class FreshStaticFiles(StaticFiles):
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-store"
        return response


app = FastAPI(title="Pill Defect Inspection Demo", lifespan=lifespan)
app.mount("/static", FreshStaticFiles(directory=str(STATIC_DIR)), name="static")


def _parse_threshold(raw: str | None) -> float | None:
    if raw is None or raw.strip() == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid anomaly threshold.") from exc
    if not math.isfinite(value) or value < 0:
        raise HTTPException(status_code=400, detail="Threshold must be finite and non-negative.")
    return value


def _decode_image(payload: bytes) -> Image.Image:
    if not 0 < len(payload) <= MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Image is empty or larger than 6 MB.")
    try:
        with Image.open(BytesIO(payload)) as source:
            if source.width * source.height > MAX_FRAME_PIXELS:
                raise HTTPException(status_code=413, detail="Image resolution is too large.")
            return source.convert("RGB")
    except HTTPException:
        raise
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode image.") from exc


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health() -> dict[str, str]:
    if inspector is None:
        raise HTTPException(status_code=503, detail="Model artifacts are still loading.")
    return {"status": "ok"}


@app.get("/api/config")
async def get_config() -> JSONResponse:
    if inspector is None:
        raise HTTPException(status_code=503, detail="Model not ready.")
    return JSONResponse({"threshold": inspector.threshold}, headers={"Cache-Control": "no-store"})


@app.get("/api/presets")
async def get_presets() -> JSONResponse:
    presets = []
    if PRESETS_DIR.exists():
        for path in sorted(PRESETS_DIR.iterdir()):
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                presets.append(
                    {
                        "id": path.stem,
                        "label": path.stem.replace("_", " ").title(),
                        "url": f"/static/presets/{path.name}",
                    }
                )
    return JSONResponse({"presets": presets}, headers={"Cache-Control": "no-store"})


@app.post("/api/predict")
async def predict(
    request: Request,
    x_anomaly_threshold: str | None = Header(default=None),
) -> JSONResponse:
    if inspector is None:
        raise HTTPException(status_code=503, detail="Model not ready.")

    threshold = _parse_threshold(x_anomaly_threshold)
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()

    if content_type == "multipart/form-data":
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' field in form upload.")
        raw_bytes = await upload.read()
    elif content_type in ALLOWED_CONTENT_TYPES:
        raw_bytes = await request.body()
    else:
        raise HTTPException(
            status_code=415,
            detail="Send a PNG, JPEG, or WebP image (raw body or multipart form).",
        )

    image = _decode_image(raw_bytes)
    try:
        started = perf_counter()
        prediction = await run_in_threadpool(inspector.predict, image, threshold=threshold)
        elapsed_ms = round((perf_counter() - started) * 1000)
        payload = prediction.to_payload(elapsed_ms=elapsed_ms, original_image=image)
    except Exception as exc:
        LOGGER.exception("Inference failed")
        raise HTTPException(status_code=500, detail="Inference failed.") from exc

    return JSONResponse(payload, headers={"Cache-Control": "no-store"})
