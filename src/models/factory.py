"""Construcción de los modelos: backbone preentrenado + cabeza de clasificación propia."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class ClassifierHead(nn.Module):
    """Cabeza de clasificación propia, con dropout opcional y capa oculta.

    Args:
        in_features: dimensión de salida del backbone.
        num_classes: número de clases.
        hidden: tamaño de la capa oculta; ``0`` usa una sola capa lineal.
        dropout: probabilidad de dropout antes de cada capa lineal.
    """

    def __init__(self, in_features: int, num_classes: int = 2, hidden: int = 0, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        if hidden:
            layers += [nn.Linear(in_features, hidden), nn.SiLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(hidden, num_classes))
        else:
            layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


#: Backbones soportados y el atributo donde vive su clasificador original.
_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier"),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier"),
}


def build_model(
    arch: str,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    head: dict | None = None,
) -> nn.Module:
    """Crea el modelo pedido con una cabeza nueva.

    Args:
        arch: clave de ``_BACKBONES``.
        num_classes: clases de salida.
        pretrained: si carga los pesos de ImageNet.
        freeze_backbone: congela todo salvo la cabeza (modo extractor de características).
        head: ``{"type": "linear"|"mlp", "hidden": int, "dropout": float}``.
    """
    if arch not in _BACKBONES:
        raise ValueError(f"Arquitectura no soportada: {arch}. Opciones: {list(_BACKBONES)}")
    builder, weights, attr = _BACKBONES[arch]
    model = builder(weights=weights if pretrained else None)
    head = head or {}
    hidden = int(head.get("hidden", 0)) if head.get("type") == "mlp" else 0
    dropout = float(head.get("dropout", 0.0))

    original = getattr(model, attr)
    if isinstance(original, nn.Sequential):  # efficientnet / convnext
        linear_idx = [i for i, m in enumerate(original) if isinstance(m, nn.Linear)][-1]
        in_features = original[linear_idx].in_features
        new_head = ClassifierHead(in_features, num_classes, hidden, dropout)
        # Se conservan las capas previas (p. ej. Flatten o LayerNorm de ConvNeXt).
        setattr(model, attr, nn.Sequential(*list(original[:linear_idx]), new_head))
    else:  # resnet
        in_features = original.in_features
        setattr(model, attr, ClassifierHead(in_features, num_classes, hidden, dropout))

    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(attr)

    return model


def split_parameters(model: nn.Module, head_attr: str = "") -> tuple[list, list]:
    """Separa los parámetros del backbone y de la cabeza, para usar learning rates distintos."""
    head_keys = ("fc.", "classifier.")
    head, backbone = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (head if name.startswith(head_keys) else backbone).append(param)
    return backbone, head


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Cuenta parámetros totales y entrenables."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def last_conv_layer(model: nn.Module) -> nn.Module:
    """Devuelve la última capa convolucional, objetivo de Grad-CAM.

    Se busca recorriendo los módulos en orden de definición, que para estas arquitecturas
    coincide con el orden de ejecución.
    """
    conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            conv = module
    if conv is None:
        raise RuntimeError("El modelo no tiene capas Conv2d")
    return conv


def feature_module(model: nn.Module, arch: str) -> nn.Module:
    """Módulo cuya salida es el mapa de características final (entrada de Grad-CAM).

    Para ResNet es ``layer4``; para EfficientNet y ConvNeXt, ``features``. Usar el bloque
    completo y no la última Conv2d suelta asegura capturar el mapa después de la
    normalización y la activación finales.
    """
    if arch.startswith("resnet"):
        return model.layer4
    return model.features
