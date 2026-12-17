"""Asynchronous FastAPI inference microservice.

Why the endpoints are ``async def`` while inference runs in a thread pool: uvicorn runs a
single event loop. If inference (native code that occupies the CPU for tens of
milliseconds) were executed directly inside a coroutine, the loop would be blocked and
**no** other request could even start being read: P99 latency would explode and
``/health`` would stop responding under load.

``asyncio.to_thread`` offloads the heavy work to a worker thread, keeping the loop free to
accept and dispatch further requests. A semaphore bounds the number of concurrent
inferences so that the CPU cores are not oversubscribed, which would degrade the latency
of every request.

Environment variables:
    OILPALM_EXPERIMENT: experiment whose model is served (default ``tuned``).
    OILPALM_ENABLE_BLOCKING: set to ``1`` to enable the ``/predict_blocking`` control endpoint.
"""
from __future__ import annotations

import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from src.api.inference import ModelBundle, compute_overlay, load_bundle, predict_array, preprocess
from src.utils.common import get_logger

LOGGER = get_logger(__name__)

STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at start-up rather than on every request."""
    logger = get_logger(__name__, log_file="artifacts/logs/api_run.log")
    experiment = os.environ.get("OILPALM_EXPERIMENT", "tuned")
    bundle = load_bundle(experiment)
    api_cfg = bundle.config["api"]
    STATE["bundle"] = bundle
    STATE["semaphore"] = asyncio.Semaphore(int(api_cfg["max_concurrent_inferences"]))
    STATE["started_at"] = time.time()
    STATE["requests"] = 0
    logger.info("API ready (experiment %s). Maximum concurrent inferences: %s",
                experiment, api_cfg["max_concurrent_inferences"])
    yield
    logger.info("API shutting down after %d requests", STATE.get("requests", 0))
    STATE.clear()


app = FastAPI(
    title="Oil Palm Detection API",
    description="Classifies satellite tiles (Planet, 3 m/px) as no_oil_palm / oil_palm, "
                "serving a verified ONNX model and returning a Grad-CAM explanation.",
    version="1.0.0",
    lifespan=lifespan,
)


def _bundle() -> ModelBundle:
    bundle = STATE.get("bundle")
    if bundle is None:
        raise HTTPException(status_code=503, detail="The model is not loaded yet")
    return bundle


@app.get("/health")
async def health() -> JSONResponse:
    """Service status and model metadata.

    Does not touch the model, so it answers immediately; under load it demonstrates that
    the event loop remains free while ``/predict`` is working.
    """
    bundle = _bundle()
    return JSONResponse({
        "status": "ok",
        "model_loaded": True,
        "uptime_s": round(time.time() - STATE["started_at"], 1),
        "requests_served": STATE["requests"],
        "inference_slots_free": STATE["semaphore"]._value,
        "model": bundle.metadata,
    })


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Satellite image (JPG/PNG)"),
    gradcam: bool = Query(True, description="Include the base64-encoded Grad-CAM overlay"),
) -> JSONResponse:
    """Classify an image and return the class, probabilities and the Grad-CAM map."""
    bundle = _bundle()
    api_cfg = bundle.config["api"]
    started = time.perf_counter()

    raw = await file.read()
    max_bytes = int(api_cfg["max_upload_mb"]) * 2**20
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File larger than {api_cfg['max_upload_mb']} MB")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Not a valid image: {exc}") from exc

    data_cfg = bundle.config["data"]
    tensor = preprocess(image, int(data_cfg["image_size"]), data_cfg["mean"], data_cfg["std"])

    # CPU-bound work leaves the event loop; the semaphore bounds how many run at once.
    async with STATE["semaphore"]:
        inference_start = time.perf_counter()
        result = await asyncio.to_thread(predict_array, bundle, tensor)
        inference_ms = (time.perf_counter() - inference_start) * 1000
        overlay_ms = 0.0
        if gradcam:
            overlay_start = time.perf_counter()
            result["gradcam_png_base64"] = await asyncio.to_thread(
                compute_overlay, bundle, tensor, image, result["predicted_index"]
            )
            overlay_ms = (time.perf_counter() - overlay_start) * 1000

    STATE["requests"] += 1
    result["timing_ms"] = {
        "inference": round(inference_ms, 2),
        "gradcam": round(overlay_ms, 2),
        "total": round((time.perf_counter() - started) * 1000, 2),
    }
    result["filename"] = file.filename
    return JSONResponse(result)


@app.post("/predict_blocking")
async def predict_blocking(file: UploadFile = File(...)) -> JSONResponse:
    """**Deliberately incorrect** control endpoint for the event-loop blocking experiment.

    Runs inference inside the event loop instead of offloading it to a thread. It is used
    to quantify how much ``/health`` degrades under load, demonstrating empirically why
    the asynchronous design is necessary. Disabled unless ``OILPALM_ENABLE_BLOCKING=1``.
    """
    if os.environ.get("OILPALM_ENABLE_BLOCKING") != "1":
        raise HTTPException(status_code=404, detail="Experimental endpoint disabled")
    bundle = _bundle()
    data_cfg = bundle.config["data"]
    raw = await file.read()
    image = Image.open(io.BytesIO(raw))
    tensor = preprocess(image, int(data_cfg["image_size"]), data_cfg["mean"], data_cfg["std"])
    started = time.perf_counter()
    result = predict_array(bundle, tensor)  # blocks the event loop on purpose
    result["timing_ms"] = {"total": round((time.perf_counter() - started) * 1000, 2)}
    STATE["requests"] += 1
    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    from src.utils.common import load_config

    cfg = load_config()["api"]
    uvicorn.run("src.api.main:app", host=cfg["host"], port=int(cfg["port"]), workers=1, log_level="warning")
