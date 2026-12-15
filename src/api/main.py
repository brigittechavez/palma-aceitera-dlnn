"""Fase 5: microservicio FastAPI asíncrono de inferencia (parte D del enunciado).

Por qué los endpoints son ``async def`` pero la inferencia va a un threadpool: uvicorn
corre un único event loop. Si dentro de una corrutina se ejecutara directamente la
inferencia (que es código C que ocupa la CPU durante decenas de milisegundos), el loop
quedaría bloqueado y **ninguna** otra petición podría ni siquiera empezar a leerse: la
latencia P99 se dispararía y ``/health`` dejaría de responder bajo carga.

Con ``asyncio.to_thread`` el trabajo pesado se delega a un hilo aparte; el loop queda libre
para aceptar y despachar más peticiones. Un semáforo limita cuántas inferencias corren a la
vez, para no saturar los núcleos y degradar la latencia de todas.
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
    """Carga el modelo una sola vez al arrancar, no en cada petición."""
    experiment = os.environ.get("PALMA_EXPERIMENT", "tuned")
    bundle = load_bundle(experiment)
    api_cfg = bundle.config["api"]
    STATE["bundle"] = bundle
    STATE["semaphore"] = asyncio.Semaphore(int(api_cfg["max_concurrent_inferences"]))
    STATE["started_at"] = time.time()
    STATE["requests"] = 0
    LOGGER.info("API lista. Concurrencia máxima de inferencia: %s", api_cfg["max_concurrent_inferences"])
    yield
    STATE.clear()


app = FastAPI(
    title="API de detección de palma aceitera",
    description="Clasifica baldosas satelitales (Planet, 3 m/px) en sin_palma / con_palma, "
                "sirviendo un modelo ONNX verificado y devolviendo una explicación Grad-CAM.",
    version="1.0.0",
    lifespan=lifespan,
)


def _bundle() -> ModelBundle:
    bundle = STATE.get("bundle")
    if bundle is None:
        raise HTTPException(status_code=503, detail="El modelo aún no está cargado")
    return bundle


@app.get("/health")
async def health() -> JSONResponse:
    """Estado del servicio y metadatos del modelo.

    No toca el modelo, así que responde de inmediato: sirve para demostrar que el event
    loop sigue libre mientras ``/predict`` trabaja.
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
    file: UploadFile = File(..., description="Imagen satelital (JPG/PNG)"),
    gradcam: bool = Query(True, description="Incluir el overlay Grad-CAM en base64"),
) -> JSONResponse:
    """Clasifica una imagen y devuelve clase, probabilidades y el mapa Grad-CAM."""
    bundle = _bundle()
    api_cfg = bundle.config["api"]
    started = time.perf_counter()

    raw = await file.read()
    max_bytes = int(api_cfg["max_upload_mb"]) * 2**20
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Archivo mayor a {api_cfg['max_upload_mb']} MB")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"No es una imagen válida: {exc}") from exc

    data_cfg = bundle.config["data"]
    tensor = preprocess(image, int(data_cfg["image_size"]), data_cfg["mean"], data_cfg["std"])

    # El trabajo que ocupa CPU sale del event loop; el semáforo acota cuántos corren a la vez.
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
    """Variante **deliberadamente incorrecta**, solo para el experimento de la defensa.

    Ejecuta la inferencia dentro del event loop en vez de delegarla a un hilo. Sirve para
    medir cuánto se degrada ``/health`` bajo carga y demostrar con números por qué la
    versión asíncrona es necesaria. Está desactivada salvo que se pida explícitamente.
    """
    if os.environ.get("PALMA_ENABLE_BLOCKING") != "1":
        raise HTTPException(status_code=404, detail="Endpoint de experimento desactivado")
    bundle = _bundle()
    data_cfg = bundle.config["data"]
    raw = await file.read()
    image = Image.open(io.BytesIO(raw))
    tensor = preprocess(image, int(data_cfg["image_size"]), data_cfg["mean"], data_cfg["std"])
    started = time.perf_counter()
    result = predict_array(bundle, tensor)  # bloquea el event loop a propósito
    result["timing_ms"] = {"total": round((time.perf_counter() - started) * 1000, 2)}
    STATE["requests"] += 1
    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn

    from src.utils.common import load_config

    cfg = load_config()["api"]
    uvicorn.run("src.api.main:app", host=cfg["host"], port=int(cfg["port"]), workers=1, log_level="warning")
