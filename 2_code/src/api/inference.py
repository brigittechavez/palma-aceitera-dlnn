"""Inference engine of the API: preprocessing, ONNX Runtime prediction and Grad-CAM.

The API deliberately uses **two engines**:

* **ONNX Runtime** produces the prediction, because the verified ONNX session is the
  deployment artifact.
* **PyTorch** computes Grad-CAM, because ONNX Runtime executes only the forward pass
  and Grad-CAM requires gradients with respect to intermediate activations.

Both load the same weights and their numerical parity is verified at export time, so the
heatmap explains the same function that produced the prediction.
"""
from __future__ import annotations

import base64
import io
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from src.export.onnx_export import make_session, onnx_path_for
from src.gradcam.gradcam import gradcam_functional, overlay_heatmap
from src.models.factory import feature_module
from src.utils.common import get_logger, load_config, read_json

LOGGER = get_logger(__name__)


def preprocess(image: Image.Image, size: int, mean: list[float], std: list[float]) -> np.ndarray:
    """Reproduce the evaluation pipeline exactly, without depending on torchvision.

    Must match ``build_transforms("test", ...)``; ``tests/test_preprocess_parity.py``
    enforces it. Any divergence would make the API serve a different input distribution
    from the one the model was evaluated on.

    Args:
        image: decoded PIL image.
        size: target side length in pixels.
        mean: per-channel normalisation mean.
        std: per-channel normalisation standard deviation.

    Returns:
        Contiguous ``float32`` array of shape ``(1, 3, size, size)``.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


@dataclass
class ModelBundle:
    """Everything the API needs to answer a request, loaded once at start-up."""

    session: Any
    torch_model: torch.nn.Module
    target_layer: torch.nn.Module
    config: dict
    metadata: dict
    input_name: str
    threshold: float
    class_names: list[str]
    # Grad-CAM registers hooks on a shared model, so calls are serialised with a lock.
    gradcam_lock: threading.Lock


def load_bundle(experiment: str = "tuned", config_path: str = "2_code/configs/config.yaml") -> ModelBundle:
    """Load the ONNX session, the PyTorch model and the experiment metadata.

    Args:
        experiment: experiment whose model is served.
        config_path: path of the YAML configuration.

    Returns:
        The populated :class:`ModelBundle`.

    Raises:
        FileNotFoundError: if the ONNX model has not been exported yet.
    """
    from scripts.export_onnx import load_trained

    cfg = load_config(config_path)
    onnx_path = onnx_path_for(cfg, experiment)
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}. Run scripts.export_onnx first.")

    session = make_session(onnx_path, int(cfg["api"]["inference_threads"]))
    torch_model, exp_cfg, ckpt = load_trained(cfg, experiment, "cpu")
    torch.set_num_threads(int(cfg["api"]["inference_threads"]))

    results = read_json(f"6_results/logs/{experiment}_results.json") or {}
    verify = read_json(f"5_models/onnx/verify_{experiment}.json") or {}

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
    LOGGER.info("Model loaded: %s | decision threshold %.4f", metadata["architecture"], metadata["decision_threshold"])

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
    """Run the ONNX session on a preprocessed batch of one image (blocking call).

    Args:
        bundle: loaded model bundle.
        tensor: output of :func:`preprocess`.

    Returns:
        Predicted class, confidence, per-class probabilities, logits, the decision
        threshold and a low-confidence flag.
    """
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
    """Compute the Grad-CAM overlay and return it as a base64-encoded PNG (blocking call).

    Args:
        bundle: loaded model bundle.
        tensor: output of :func:`preprocess`.
        original: original image, used as the overlay background.
        class_index: class to explain.

    Returns:
        Base64 string of the PNG overlay.
    """
    batch = torch.from_numpy(tensor)
    # The model is shared across requests and the hooks mutate its state: serialise.
    with bundle.gradcam_lock:
        cam = gradcam_functional(bundle.torch_model, bundle.target_layer, batch, class_index)[0]
    # Same EXIF orientation as in preprocess(), so the heatmap aligns with the image.
    image_rgb = np.asarray(ImageOps.exif_transpose(original).convert("RGB"))
    if image_rgb.shape[:2] != cam.shape:
        cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (image_rgb.shape[1], image_rgb.shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0
    blended = overlay_heatmap(image_rgb, cam)
    buffer = io.BytesIO()
    Image.fromarray(blended).save(buffer, format="PNG", optimize=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
