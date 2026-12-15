"""Motor de inferencia de la API: preprocesamiento, ONNX Runtime y Grad-CAM.

La API usa **dos motores a propósito**:

* **ONNX Runtime** produce la predicción, porque el enunciado pide servir la sesión ONNX ya
  verificada; es además el artefacto que se despliega.
* **PyTorch** calcula el Grad-CAM, porque ONNX Runtime ejecuta solo la pasada hacia
  adelante y Grad-CAM necesita gradientes respecto a las activaciones intermedias.

Ambos cargan los mismos pesos, y la paridad numérica entre ellos está verificada en la
fase 3, así que el mapa explica la misma función que produjo la predicción.
"""
from __future__ import annotations

import base64
import io
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from src.export.onnx_export import make_session
from src.gradcam.gradcam import gradcam_functional, overlay_heatmap
from src.models.factory import feature_module
from src.utils.common import get_logger, load_config, resolve

LOGGER = get_logger(__name__)


def preprocess(image: Image.Image, size: int, mean: list[float], std: list[float]) -> np.ndarray:
    """Replica exactamente el pipeline de evaluación, sin depender de torchvision.

    Debe coincidir con ``build_transforms("test", ...)``; ``tests/test_preprocess_parity.py``
    lo comprueba. Si divergieran, la API serviría una distribución distinta a la evaluada.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax numéricamente estable por filas."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


@dataclass
class ModelBundle:
    """Todo lo que la API necesita para responder, cargado una sola vez al arrancar."""

    session: Any
    torch_model: torch.nn.Module
    target_layer: torch.nn.Module
    config: dict
    metadata: dict
    input_name: str
    threshold: float
    class_names: list[str]
    # Grad-CAM registra hooks sobre un modelo compartido: se serializa con un lock.
    gradcam_lock: threading.Lock


def load_bundle(experiment: str = "tuned", config_path: str = "configs/config.yaml") -> ModelBundle:
    """Carga la sesión ONNX, el modelo PyTorch y los metadatos del experimento."""
    from scripts.export_onnx import load_trained

    cfg = load_config(config_path)
    onnx_path = resolve(str(cfg["export"]["onnx_path"]).replace("tuned", experiment))
    if not onnx_path.exists():
        raise FileNotFoundError(f"Falta el modelo ONNX: {onnx_path}. Ejecuta scripts.export_onnx primero.")

    session = make_session(onnx_path, int(cfg["api"]["inference_threads"]))
    torch_model, exp_cfg, ckpt = load_trained(cfg, experiment, "cpu")
    torch.set_num_threads(int(cfg["api"]["inference_threads"]))

    results_path = resolve(f"artifacts/logs/{experiment}_results.json")
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    verify_path = resolve(f"artifacts/onnx/verify_{experiment}.json")
    verify = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.exists() else {}

    metadata = {
        "experiment": experiment,
        "architecture": exp_cfg["arch"],
        "onnx_file": onnx_path.name,
        "onnx_size_mb": round(onnx_path.stat().st_size / 2**20, 2),
        "checkpoint_file": Path(ckpt).name,
        "opset": verify.get("structure", {}).get("opset"),
        "providers": session.get_providers(),
        "input_shape": [d or "batch" for d in session.get_inputs()[0].shape],
        "decision_threshold": results.get("threshold", 0.5),
        "test_metrics": {
            k: round(v, 4) for k, v in results.get("test_metrics_at_threshold", {}).items()
            if k in ("accuracy", "f1_pos", "f1_macro", "precision_pos", "recall_pos", "roc_auc", "pr_auc")
        },
        "onnx_parity": {
            "max_abs_logit_diff": verify.get("parity", {}).get("max_abs_logit_diff"),
            "top1_agreement_pct": verify.get("parity", {}).get("top1_agreement_pct"),
        },
        "dataset": "WiDS Datathon 2019 (Planet, 3 m/px, Borneo)",
    }
    LOGGER.info("Modelo cargado: %s | umbral %.4f", metadata["architecture"], metadata["decision_threshold"])

    return ModelBundle(
        session=session,
        torch_model=torch_model,
        target_layer=feature_module(torch_model, exp_cfg["arch"]),
        config=cfg,
        metadata=metadata,
        input_name=cfg["export"]["input_name"],
        threshold=float(results.get("threshold", 0.5)),
        class_names=list(cfg["data"]["class_names"]),
        gradcam_lock=threading.Lock(),
    )


def predict_array(bundle: ModelBundle, tensor: np.ndarray) -> dict[str, Any]:
    """Ejecuta la sesión ONNX sobre un lote ya preprocesado. Es una función bloqueante."""
    logits = bundle.session.run(None, {bundle.input_name: tensor})[0]
    probabilities = softmax(logits)[0]
    prob_positive = float(probabilities[1])
    index = int(prob_positive >= bundle.threshold)
    return {
        "predicted_class": bundle.class_names[index],
        "predicted_index": index,
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(p) for name, p in zip(bundle.class_names, probabilities)},
        "logits": [float(v) for v in logits[0]],
        "threshold": bundle.threshold,
        "low_confidence": bool(float(probabilities[index]) < float(bundle.config["api"]["low_confidence_threshold"])),
    }


def compute_overlay(bundle: ModelBundle, tensor: np.ndarray, original: Image.Image, class_index: int) -> str:
    """Calcula el Grad-CAM y devuelve el overlay como PNG en base64. Es bloqueante."""
    batch = torch.from_numpy(tensor)
    # El modelo es compartido entre peticiones y los hooks mutan su estado: se serializa.
    with bundle.gradcam_lock:
        cam = gradcam_functional(bundle.torch_model, bundle.target_layer, batch, class_index)[0]
    image_rgb = np.asarray(original.convert("RGB"))
    if image_rgb.shape[:2] != cam.shape:
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (image_rgb.shape[1], image_rgb.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
    blended = overlay_heatmap(image_rgb, cam)
    buffer = io.BytesIO()
    Image.fromarray(blended).save(buffer, format="PNG", optimize=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
