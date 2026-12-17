"""Batch inference helpers shared by the evaluation scripts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.transforms import build_transforms
from src.models.factory import build_model
from src.utils.common import resolve


def load_trained_model(cfg: dict, experiment: str, run_name: str | None = None,
                       device: str | torch.device = "cpu") -> torch.nn.Module:
    """Rebuild the architecture of ``experiment`` and load its best checkpoint in eval mode.

    Args:
        cfg: full configuration.
        experiment: key of ``cfg["experiments"]`` (defines the architecture).
        run_name: checkpoint prefix; defaults to the experiment name (``tuned_seed7`` for a
            seed replicate of ``tuned``).
        device: target device.
    """
    exp_cfg = cfg["experiments"][experiment]
    model = build_model(exp_cfg["arch"], num_classes=2, pretrained=False,
                        freeze_backbone=False, head=exp_cfg["head"])
    ckpt = resolve(f"{cfg['train_common']['checkpoint_dir']}/{run_name or experiment}_best.pt")
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    return model.to(device).eval()


def load_rgb(path: str | Path) -> np.ndarray:
    """Read an image file as an ``(H, W, 3)`` uint8 array."""
    return np.asarray(Image.open(path).convert("RGB"))


def to_tensor_batch(images: list[np.ndarray], data_cfg: dict) -> torch.Tensor:
    """Apply the deterministic evaluation transform to a list of uint8 RGB arrays."""
    transform = build_transforms("test", data_cfg)
    return torch.stack([transform(torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)) for im in images])


@torch.no_grad()
def predict_proba(model: torch.nn.Module, images: list[np.ndarray], data_cfg: dict,
                  device: str | torch.device = "cpu", batch_size: int = 64) -> np.ndarray:
    """Return the ``oil_palm`` probability of every image, using the evaluation pipeline."""
    model.eval()
    out = []
    for start in range(0, len(images), batch_size):
        batch = to_tensor_batch(images[start:start + batch_size], data_cfg).to(device)
        out.append(torch.softmax(model(batch).float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def degrade_resolution(image: np.ndarray, source_gsd: float = 3.0, target_gsd: float = 10.0) -> np.ndarray:
    """Simulate a coarser sensor: area-downsample to ``target_gsd`` and upsample back.

    A 256 px tile at 3 m becomes 77 px at 10 m and is then resized to 256 px with the same
    bicubic interpolation used for the Sentinel-2 patches, so the only difference left
    between the two is the sensor itself, not the resampling path.
    """
    size = image.shape[0]
    small = max(int(round(size * source_gsd / target_gsd)), 1)
    low = Image.fromarray(image).resize((small, small), Image.BOX)
    return np.asarray(low.resize((size, size), Image.BICUBIC))


def match_channel_moments(images: list[np.ndarray], target_mean: np.ndarray, target_std: np.ndarray) -> list[np.ndarray]:
    """Domain-level colour standardisation (a test-time adaptation baseline).

    The per-channel mean and standard deviation of the *whole target set* are mapped to
    those of the source training set. Statistics are pooled over the domain rather than
    computed per image, so the transformation is identical for every image and cannot
    erase class-specific colour differences inside one tile.
    """
    stack = np.stack(images).astype(np.float32)
    mean = stack.mean(axis=(0, 1, 2))
    std = stack.std(axis=(0, 1, 2)) + 1e-6
    adapted = (stack - mean) / std * target_std + target_mean
    return [im for im in np.clip(adapted, 0, 255).astype(np.uint8)]
