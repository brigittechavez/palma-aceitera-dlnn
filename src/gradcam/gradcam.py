"""Grad-CAM implemented from first principles.

Grad-CAM (Selvaraju et al., 2017) explains the score of a class ``c`` by highlighting the
regions of a feature map that increase it the most.

The importance weight of each channel ``k`` is the spatial average of the gradient of
the class score with respect to that feature map:

    alpha_k^c = (1 / Z) * sum_i sum_j  d y^c / d A^k_ij

and the final map is the weighted combination of the feature maps, passed through a ReLU:

    L^c = ReLU( sum_k alpha_k^c * A^k )

The final ReLU keeps only the evidence that *supports* the class; negative values
correspond to evidence for other classes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class GradCAM:
    """Compute Grad-CAM maps on a target layer through forward hooks.

    Args:
        model: trained network.
        target_layer: module whose output is used as the feature map ``A``. It should be
            the last convolutional layer (or block), which retains spatial information
            with the highest semantic content.

    Example:
        >>> cam = GradCAM(model, model.layer4)
        >>> heatmap, logits = cam(batch, class_index=1)
        >>> cam.close()
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles: list[Any] = [target_layer.register_forward_hook(self._save_activation)]

    def _save_activation(self, module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
        """Store the feature map ``A`` and attach a hook that captures its gradient.

        The hook is registered on the output tensor itself rather than through
        ``register_full_backward_hook`` on the module, so that exactly ``dA^k`` is
        captured regardless of whether the module input requires a gradient.
        """
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def __call__(
        self, images: torch.Tensor, class_index: int | torch.Tensor | None = None, normalize: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the heatmaps for a batch.

        Args:
            images: normalised tensor of shape ``(N, 3, H, W)``.
            class_index: class to explain. ``None`` explains the predicted class of
                each image.
            normalize: rescale each map to [0, 1] so that it can be overlaid.

        Returns:
            ``(maps, logits)`` where ``maps`` has shape ``(N, H, W)``.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        # Grad-CAM needs gradients with respect to intermediate activations, so
        # torch.no_grad() must NOT be used here. The graph is enabled even if the weights
        # are frozen, because the gradient of interest is that of the activation.
        self.activations = self.gradients = None
        with torch.enable_grad():
            images = images.clone().detach().requires_grad_(True)
            logits = self.model(images)

            if class_index is None:
                targets = logits.argmax(dim=1)
            elif isinstance(class_index, int):
                targets = torch.full((logits.shape[0],), class_index, dtype=torch.long, device=logits.device)
            else:
                targets = class_index.to(logits.device)

            # Sum of the batch scores y^c: each sample only influences its own activation,
            # so a single backward pass yields the gradients of all samples.
            score = logits.gather(1, targets.unsqueeze(1)).sum()
            score.backward()

        assert self.activations is not None and self.gradients is not None, "The hooks captured nothing"
        # alpha_k^c: spatial mean of the gradient (global average pooling over i, j).
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1))

        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1), size=images.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)

        cam_np = cam.detach().cpu().numpy()
        if normalize:
            flat = cam_np.reshape(len(cam_np), -1)
            minimum = flat.min(axis=1).reshape(-1, 1, 1)
            maximum = flat.max(axis=1).reshape(-1, 1, 1)
            cam_np = (cam_np - minimum) / np.maximum(maximum - minimum, 1e-8)
        return cam_np, logits.detach().cpu().numpy()

    def close(self) -> None:
        """Remove the hooks. Required before exporting or serving the model."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def gradcam_functional(
    model: nn.Module, target_layer: nn.Module, images: torch.Tensor, class_index: int | None = None
) -> np.ndarray:
    """Stateless Grad-CAM variant intended for the API.

    Registers the hooks, computes the maps and removes the hooks within a single call.
    This is safer when concurrent requests share the same model object, because no
    state is left attached between calls.

    Args:
        model: trained network.
        target_layer: feature module to explain.
        images: normalised tensor of shape ``(N, 3, H, W)``.
        class_index: class to explain; ``None`` uses the predicted class.

    Returns:
        Normalised maps of shape ``(N, H, W)``.
    """
    with GradCAM(model, target_layer) as cam:
        maps, _ = cam(images, class_index)
    return maps


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend the heatmap over the original image.

    Args:
        image_rgb: image of shape ``(H, W, 3)``, uint8 or float in [0, 1].
        cam: map of shape ``(H, W)`` in [0, 1].
        alpha: weight of the heatmap in the blend.

    Returns:
        ``(H, W, 3)`` uint8 image, ready to be saved or base64-encoded.
    """
    import cv2

    if image_rgb.dtype != np.uint8:
        image_rgb = (np.clip(image_rgb, 0, 1) * 255).astype(np.uint8)
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.clip((1 - alpha) * image_rgb + alpha * heat, 0, 255).astype(np.uint8)


def cam_mass_in_mask(cam: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of the heatmap's total mass that falls inside a mask.

    Quantifies whether the model attends to a semantically valid region instead of
    relying on visual inspection alone.

    Args:
        cam: heatmap of shape ``(H, W)``.
        mask: boolean or 0/1 mask of the same shape.

    Returns:
        Fraction in [0, 1]; 0 if the map is empty.
    """
    total = float(cam.sum())
    return float(cam[mask.astype(bool)].sum() / total) if total else 0.0
