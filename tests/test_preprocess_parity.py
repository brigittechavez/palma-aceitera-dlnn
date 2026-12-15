"""Verifica que el preprocesamiento de la API coincide con el de evaluación.

Es la prueba más importante del servicio: si divergieran aunque fuera un poco, el modelo
en producción vería una distribución distinta a la que se midió en test, y las métricas del
informe no describirían lo que realmente hace la API.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.api.inference import preprocess, softmax
from src.data.transforms import build_transforms

DATA_CFG = {
    "image_size": 256,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def random_image(size: tuple[int, int], seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


@pytest.mark.parametrize("size", [(256, 256), (300, 300), (256, 200)])
def test_api_preprocess_matches_eval_transform(size: tuple[int, int]) -> None:
    """La ruta PIL+NumPy de la API y la ruta torchvision de evaluación deben coincidir."""
    image = random_image(size, seed=sum(size))
    api_tensor = preprocess(image, DATA_CFG["image_size"], DATA_CFG["mean"], DATA_CFG["std"])

    transform = build_transforms("test", DATA_CFG)
    torch_input = torch.from_numpy(np.asarray(image)).permute(2, 0, 1)
    eval_tensor = transform(torch_input).unsqueeze(0).numpy()

    assert api_tensor.shape == eval_tensor.shape == (1, 3, 256, 256)
    # Tolerancia amplia solo para imágenes que requieren redimensionado (interpolación
    # distinta entre PIL y torchvision); para 256x256 debe ser prácticamente exacto.
    tolerance = 1e-5 if size == (256, 256) else 0.25
    assert np.abs(api_tensor - eval_tensor).max() < tolerance


def test_preprocess_normalization_is_correct() -> None:
    """Un píxel conocido debe transformarse al valor que dicta la fórmula de normalización."""
    image = Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8))
    tensor = preprocess(image, 256, DATA_CFG["mean"], DATA_CFG["std"])
    for channel, (mean, std) in enumerate(zip(DATA_CFG["mean"], DATA_CFG["std"])):
        assert tensor[0, channel].mean() == pytest.approx((1.0 - mean) / std, abs=1e-5)


def test_preprocess_output_is_contiguous_float32() -> None:
    """ONNX Runtime exige float32 contiguo; si no, falla o copia en silencio."""
    tensor = preprocess(random_image((256, 256)), 256, DATA_CFG["mean"], DATA_CFG["std"])
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]


def test_grayscale_and_rgba_are_converted() -> None:
    """Las imágenes en escala de grises o con canal alfa deben convertirse a 3 canales."""
    for mode in ("L", "RGBA", "P"):
        image = random_image((256, 256)).convert(mode)
        assert preprocess(image, 256, DATA_CFG["mean"], DATA_CFG["std"]).shape == (1, 3, 256, 256)


def test_softmax_matches_torch() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 2)).astype(np.float32) * 10
    expected = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    assert np.abs(softmax(logits) - expected).max() < 1e-6


def test_softmax_is_numerically_stable() -> None:
    """Logits grandes no deben desbordar."""
    out = softmax(np.array([[1000.0, 999.0]], dtype=np.float32))
    assert np.isfinite(out).all() and out.sum() == pytest.approx(1.0)
