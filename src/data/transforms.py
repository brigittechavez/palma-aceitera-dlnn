"""Data transforms, including two custom augmentations designed for satellite imagery.

Standard torchvision augmentations target ground-level photographs, which have a
canonical "up" direction and perspective. Nadir satellite tiles have neither, so two
domain-specific transforms are implemented:

* :class:`RandomD4` applies a symmetry of the square (dihedral group D4: four rotations
  times two reflections). It is exact, involves no interpolation, and encodes the fact
  that tile orientation is arbitrary.
* :class:`SyntheticHaze` simulates haze or a thin atmospheric veil, the most common
  degradation in optical imagery over tropical regions such as Borneo.
"""
from __future__ import annotations

import random

import torch
from torchvision.transforms import v2


class RandomD4(torch.nn.Module):
    """Apply one of the eight symmetries of the square, chosen uniformly at random.

    Uses ``torch.rot90`` for the 90-degree rotations and ``torch.flip`` for the
    reflection, so no interpolation blur or artificial borders are introduced.

    Args:
        p: probability of applying the transform.
    """

    def __init__(self, p: float = 1.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        k = random.randint(0, 3)
        if k:
            img = torch.rot90(img, k, dims=(-2, -1))
        if random.random() < 0.5:
            img = torch.flip(img, dims=(-1,))
        return img

    def extra_repr(self) -> str:
        return f"p={self.p}"


class SyntheticHaze(torch.nn.Module):
    """Simulate atmospheric haze by blending the image with a non-uniform bright veil.

    Follows the classical atmospheric scattering model ``I = J * t + A * (1 - t)``, where
    ``J`` is the clean scene, ``A`` the ambient light and ``t`` the transmission. Here
    ``t`` is a smooth random gradient, so the haze covers the tile unevenly, as it does
    in real acquisitions.

    Args:
        p: probability of applying the transform.
        intensity: range of the maximum veil opacity.
    """

    def __init__(self, p: float = 0.2, intensity: tuple[float, float] = (0.1, 0.45)) -> None:
        super().__init__()
        self.p = p
        self.intensity = intensity

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return img
        strength = random.uniform(*self.intensity)
        h, w = img.shape[-2:]
        # Smooth gradient: sampled at low resolution and upsampled bilinearly.
        coarse = torch.rand(1, 1, 4, 4, device=img.device, dtype=img.dtype)
        veil = torch.nn.functional.interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)[0]
        veil = veil * strength
        ambient = random.uniform(0.75, 1.0)
        return (img * (1 - veil) + ambient * veil).clamp(0, 1)

    def extra_repr(self) -> str:
        return f"p={self.p}, intensity={self.intensity}"


def build_transforms(mode: str, cfg: dict, augment: str = "minimal", params: dict | None = None) -> v2.Compose:
    """Build the transform pipeline.

    Args:
        mode: ``"train"`` enables augmentation; any other value returns the deterministic
            evaluation pipeline, which the inference API must reproduce exactly.
        cfg: the ``data`` section of the configuration (mean, std, image size).
        augment: ``"minimal"`` (baseline) or ``"strong"`` (tuned model).
        params: parameters of the strong augmentation policy.

    Returns:
        A ``torchvision.transforms.v2.Compose`` pipeline.
    """
    params = params or {}
    size = cfg["image_size"]
    normalize = [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=cfg["mean"], std=cfg["std"]),
    ]

    if mode != "train":
        # Tiles are already 256x256; Resize only acts on inputs of a different size.
        return v2.Compose([v2.Resize((size, size), antialias=True), *normalize])

    if augment == "minimal":
        return v2.Compose([v2.Resize((size, size), antialias=True), v2.RandomHorizontalFlip(0.5), *normalize])

    jitter = params.get("color_jitter", {})
    return v2.Compose(
        [
            v2.Resize((size, size), antialias=True),
            RandomD4(p=1.0),
            v2.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.11), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            SyntheticHaze(p=params.get("haze_p", 0.2)),
            v2.ColorJitter(
                brightness=jitter.get("brightness", 0.2),
                contrast=jitter.get("contrast", 0.2),
                saturation=jitter.get("saturation", 0.1),
                hue=jitter.get("hue", 0.0),
            ),
            v2.Normalize(mean=cfg["mean"], std=cfg["std"]),
            v2.RandomErasing(p=params.get("random_erasing_p", 0.1), scale=(0.02, 0.1)),
        ]
    )
