"""Fase 4: Grad-CAM implementado desde cero.

Grad-CAM (Selvaraju et al., 2017) explica la puntuación de una clase ``c`` resaltando las
regiones del mapa de características que más la aumentan.

El peso de importancia de cada canal ``k`` es el promedio espacial de los gradientes de la
puntuación de la clase respecto a ese mapa:

    alpha_k^c = (1 / Z) * sum_i sum_j  d y^c / d A^k_ij

y el mapa final es la combinación lineal de los mapas con esos pesos, pasada por ReLU:

    L^c = ReLU( sum_k alpha_k^c * A^k )

La ReLU final se queda solo con lo que *apoya* la clase: los valores negativos
corresponden a evidencia a favor de otras clases.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn


class GradCAM:
    """Calcula mapas Grad-CAM sobre una capa objetivo mediante hooks.

    Args:
        model: red ya entrenada.
        target_layer: módulo cuya salida se usa como mapa de características ``A``.
            Debe ser la última capa convolucional (o el último bloque), porque conserva
            la información espacial con la mayor carga semántica.

    Ejemplo:
        >>> cam = GradCAM(model, model.layer4)
        >>> heatmap = cam(batch, class_index=1)
        >>> cam.close()
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles: list[Any] = [target_layer.register_forward_hook(self._save_activation)]

    def _save_activation(self, module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
        """Guarda el mapa de características A y engancha la captura de su gradiente.

        Se registra el hook sobre el propio tensor de salida en vez de usar
        ``register_full_backward_hook`` sobre el módulo: así se captura exactamente
        dA^k, sin depender de que la entrada del módulo requiera gradiente.
        """
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def __call__(
        self, images: torch.Tensor, class_index: int | torch.Tensor | None = None, normalize: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        """Genera el mapa de calor para el lote dado.

        Args:
            images: tensor ``(N, 3, H, W)`` ya normalizado.
            class_index: clase a explicar. ``None`` usa la clase predicha de cada imagen.
            normalize: escala cada mapa a [0, 1] para poder superponerlo.

        Returns:
            ``(mapas, logits)`` donde ``mapas`` tiene forma ``(N, H, W)``.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        # Grad-CAM necesita gradientes respecto a las activaciones intermedias, así que
        # aquí NO se usa torch.no_grad(). Se habilita el grafo aunque los pesos estuvieran
        # congelados, porque el gradiente que interesa es el de la activación, no el del peso.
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

            # Suma de las puntuaciones y^c del lote: como cada muestra solo influye en su
            # propia activación, un único backward produce los gradientes de todas.
            score = logits.gather(1, targets.unsqueeze(1)).sum()
            score.backward()

        assert self.activations is not None and self.gradients is not None, "Los hooks no capturaron nada"
        # alpha_k^c: promedio espacial del gradiente (global average pooling sobre i, j)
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
        """Quita los hooks. Imprescindible antes de exportar o servir el modelo."""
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
    """Variante sin hooks persistentes, pensada para la API.

    Registra los hooks, calcula y los retira en el mismo llamado. Es más segura cuando
    varias peticiones concurrentes comparten el mismo objeto modelo, porque no deja estado
    colgado entre llamadas.
    """
    with GradCAM(model, target_layer) as cam:
        maps, _ = cam(images, class_index)
    return maps


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpone el mapa de calor sobre la imagen original.

    Args:
        image_rgb: imagen ``(H, W, 3)`` en uint8 o float en [0, 1].
        cam: mapa ``(H, W)`` en [0, 1].
        alpha: peso del mapa en la mezcla.

    Returns:
        Imagen ``(H, W, 3)`` uint8 lista para guardar o enviar en base64.
    """
    import cv2

    if image_rgb.dtype != np.uint8:
        image_rgb = (np.clip(image_rgb, 0, 1) * 255).astype(np.uint8)
    heat = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.clip((1 - alpha) * image_rgb + alpha * heat, 0, 255).astype(np.uint8)


def cam_mass_in_mask(cam: np.ndarray, mask: np.ndarray) -> float:
    """Fracción de la "energía" del mapa que cae dentro de una máscara.

    Sirve para cuantificar si el modelo mira una región semánticamente válida en vez de
    juzgarlo solo a ojo.
    """
    total = float(cam.sum())
    return float(cam[mask.astype(bool)].sum() / total) if total else 0.0
