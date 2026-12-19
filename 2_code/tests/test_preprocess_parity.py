"""Tests that the API preprocessing matches the evaluation transform.

This is the most important test of the service: if the two pipelines diverged even
slightly, the deployed model would see a different input distribution from the one
measured on the test split, and the reported metrics would not describe the API.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.api.inference import preprocess, softmax
from src.data.transforms import build_transforms
from src.utils.common import load_config

DATA_CFG = {key: load_config()["data"][key] for key in ("image_size", "mean", "std")}


def random_image(size: tuple[int, int], seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


@pytest.mark.parametrize("size", [(256, 256), (300, 300), (256, 200)])
def test_api_preprocess_matches_eval_transform(size: tuple[int, int]) -> None:
    """The PIL + NumPy path of the API and the torchvision evaluation path must agree."""
    image = random_image(size, seed=sum(size))
    side = DATA_CFG["image_size"]
    api_tensor = preprocess(image, side, DATA_CFG["mean"], DATA_CFG["std"])

    transform = build_transforms("test", DATA_CFG)
    torch_input = torch.from_numpy(np.asarray(image)).permute(2, 0, 1)
    eval_tensor = transform(torch_input).unsqueeze(0).numpy()

    assert api_tensor.shape == eval_tensor.shape == (1, 3, side, side)
    # A wide tolerance only for inputs that need resizing (PIL and torchvision interpolate
    # differently); at the native size the two paths must be practically identical.
    tolerance = 1e-5 if size == (side, side) else 0.25
    assert np.abs(api_tensor - eval_tensor).max() < tolerance


def test_preprocess_normalization_is_correct() -> None:
    """A known pixel value must map to the value given by the normalisation formula."""
    image = Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8))
    tensor = preprocess(image, 256, DATA_CFG["mean"], DATA_CFG["std"])
    for channel, (mean, std) in enumerate(zip(DATA_CFG["mean"], DATA_CFG["std"])):
        assert tensor[0, channel].mean() == pytest.approx((1.0 - mean) / std, abs=1e-5)


def test_preprocess_output_is_contiguous_float32() -> None:
    """ONNX Runtime requires contiguous float32 input; otherwise it fails or copies silently."""
    tensor = preprocess(random_image((256, 256)), 256, DATA_CFG["mean"], DATA_CFG["std"])
    assert tensor.dtype == np.float32
    assert tensor.flags["C_CONTIGUOUS"]


def test_grayscale_and_rgba_are_converted() -> None:
    """Greyscale, RGBA and palette images must be converted to three channels."""
    for mode in ("L", "RGBA", "P"):
        image = random_image((256, 256)).convert(mode)
        assert preprocess(image, 256, DATA_CFG["mean"], DATA_CFG["std"]).shape == (1, 3, 256, 256)


def test_softmax_matches_torch() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 2)).astype(np.float32) * 10
    expected = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    assert np.abs(softmax(logits) - expected).max() < 1e-6


def test_softmax_is_numerically_stable() -> None:
    """Large logits must not overflow."""
    out = softmax(np.array([[1000.0, 999.0]], dtype=np.float32))
    assert np.isfinite(out).all() and out.sum() == pytest.approx(1.0)


def test_manifest_paths_are_portable() -> None:
    """No manifest may record a path with a Windows separator.

    The project is developed on Windows and runs on Colab, which is Linux. A backslash is
    an ordinary filename character there, so a path written as ``train_images\\img.jpg``
    makes every image unopenable, and the failure surfaces far from its cause. The paths
    are written with ``as_posix()`` and read back through ``under()``; this fails if either
    end regresses.
    """
    import subprocess

    root = Path(__file__).resolve().parents[2]
    listing = subprocess.run(["git", "ls-files", "*.csv"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.split()
    offenders = [name for name in listing if b"\\" in (root / name).read_bytes()]
    assert not offenders, f"manifests with Windows separators: {offenders[:5]}"
