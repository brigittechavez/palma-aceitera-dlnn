"""Tests of the Grad-CAM implementation.

The central test is a controlled experiment: a small CNN is trained on images in which
the only evidence for the positive class is a patch in a known corner. If Grad-CAM is
correct, its map must concentrate on that corner. This verifies behaviour, not merely
that the code runs without error.
"""
from __future__ import annotations

import io

import numpy as np
import pytest
import torch
from torch import nn

from src.gradcam.gradcam import GradCAM, cam_mass_in_mask, gradcam_functional, overlay_heatmap


class TinyCNN(nn.Module):
    """Minimal CNN with an identifiable feature block."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(self.features(x)).flatten(1))


def make_corner_dataset(n: int = 96, size: int = 32, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Noise images; class 1 carries a bright patch in the top-left corner."""
    rng = np.random.default_rng(seed)
    images = rng.random((n, 3, size, size)).astype(np.float32) * 0.3
    labels = np.zeros(n, dtype=np.int64)
    labels[: n // 2] = 1
    images[: n // 2, :, : size // 4, : size // 4] += 0.9
    return torch.from_numpy(images), torch.from_numpy(labels)


@pytest.fixture(scope="module")
def trained_corner_model():
    """Train the CNN until it separates the two classes reliably."""
    torch.manual_seed(0)
    images, labels = make_corner_dataset()
    model = TinyCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    criterion = nn.CrossEntropyLoss()
    for _ in range(120):
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        accuracy = (model(images).argmax(1) == labels).float().mean().item()
    assert accuracy > 0.95, f"The test model did not learn (accuracy {accuracy:.2f})"
    return model, images, labels


def test_gradcam_localizes_the_evidence(trained_corner_model) -> None:
    """The map must concentrate where the class-defining patch is."""
    model, images, labels = trained_corner_model
    positives = images[labels == 1][:8]
    with GradCAM(model, model.features) as cam_engine:
        cams, _ = cam_engine(positives, class_index=1)

    size = positives.shape[-1]
    mask = np.zeros((size, size), dtype=bool)
    mask[: size // 4, : size // 4] = True  # the corner holding the evidence
    area_fraction = mask.mean()  # 1/16 = 0.0625

    masses = [cam_mass_in_mask(cam, mask) for cam in cams]
    mean_mass = float(np.mean(masses))
    # For a uniform map, the mass in the corner would equal its area fraction.
    assert mean_mass > 4 * area_fraction, (
        f"Grad-CAM does not localise the evidence: {mean_mass:.3f} of the mass in a region "
        f"covering {area_fraction:.3f} of the image"
    )


def test_gradcam_output_shape_and_range(trained_corner_model) -> None:
    """Maps have the input's spatial shape and lie in [0, 1]."""
    model, images, _ = trained_corner_model
    with GradCAM(model, model.features) as cam_engine:
        cams, logits = cam_engine(images[:4], class_index=1)
    assert cams.shape == (4, images.shape[-2], images.shape[-1])
    assert logits.shape == (4, 2)
    assert cams.min() >= 0.0 and cams.max() <= 1.0 + 1e-6


def test_functional_variant_matches_hooks(trained_corner_model) -> None:
    """The stateless variant used by the API must produce the same map as the hook-based one."""
    model, images, _ = trained_corner_model
    with GradCAM(model, model.features) as cam_engine:
        with_hooks, _ = cam_engine(images[:3], class_index=1)
    functional = gradcam_functional(model, model.features, images[:3], class_index=1)
    assert np.abs(with_hooks - functional).max() < 1e-6


def test_hooks_are_removed_after_close(trained_corner_model) -> None:
    """After closing, no hook may remain on the model; otherwise ONNX export would be affected."""
    model, images, _ = trained_corner_model
    engine = GradCAM(model, model.features)
    engine(images[:2], class_index=1)
    engine.close()
    assert len(model.features._forward_hooks) == 0
    assert not getattr(model.features, "_full_backward_hooks", {})
    # The model must still export to ONNX with no hook interfering.
    torch.onnx.export(model, torch.randn(1, 3, 32, 32), io.BytesIO(), dynamo=False)


def test_different_classes_give_different_maps(trained_corner_model) -> None:
    """Explaining class 0 and class 1 cannot produce the same map."""
    model, images, labels = trained_corner_model
    sample = images[labels == 1][:4]
    with GradCAM(model, model.features) as engine:
        cam_pos, _ = engine(sample, class_index=1)
    with GradCAM(model, model.features) as engine:
        cam_neg, _ = engine(sample, class_index=0)
    assert np.abs(cam_pos - cam_neg).max() > 0.1


def test_overlay_returns_valid_image() -> None:
    """The overlay keeps the image shape and the uint8 dtype."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    cam = rng.random((64, 64)).astype(np.float32)
    blended = overlay_heatmap(image, cam)
    assert blended.shape == image.shape and blended.dtype == np.uint8


def test_cam_mass_in_mask_bounds() -> None:
    """A uniform map places in each region a mass equal to its area fraction."""
    cam = np.ones((10, 10), dtype=np.float32)
    full = np.ones((10, 10), dtype=bool)
    half = np.zeros((10, 10), dtype=bool)
    half[:5] = True
    assert cam_mass_in_mask(cam, full) == pytest.approx(1.0)
    assert cam_mass_in_mask(cam, half) == pytest.approx(0.5)
