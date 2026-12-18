"""Model construction: pretrained backbone plus a custom classification head."""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class ClassifierHead(nn.Module):
    """Classification head with an optional hidden layer and dropout.

    Args:
        in_features: output dimension of the backbone.
        num_classes: number of classes.
        hidden: size of the hidden layer; ``0`` yields a single linear layer.
        dropout: dropout probability applied before each linear layer.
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


#: Supported backbones: (builder, ImageNet weights, attribute holding the original classifier).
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
    """Build the requested backbone with a freshly initialised head.

    Args:
        arch: key of ``_BACKBONES``.
        num_classes: number of output classes.
        pretrained: load ImageNet weights.
        freeze_backbone: freeze everything except the head (feature-extractor mode).
        head: ``{"type": "linear"|"mlp", "hidden": int, "dropout": float}``.

    Returns:
        The assembled model.
    """
    if arch not in _BACKBONES:
        raise ValueError(f"Unsupported architecture: {arch}. Options: {list(_BACKBONES)}")
    builder, weights, attr = _BACKBONES[arch]
    model = builder(weights=weights if pretrained else None)
    head = head or {}
    hidden = int(head.get("hidden", 0)) if head.get("type") == "mlp" else 0
    dropout = float(head.get("dropout", 0.0))

    original = getattr(model, attr)
    if isinstance(original, nn.Sequential):  # EfficientNet / ConvNeXt
        linear_idx = [i for i, m in enumerate(original) if isinstance(m, nn.Linear)][-1]
        in_features = original[linear_idx].in_features
        new_head = ClassifierHead(in_features, num_classes, hidden, dropout)
        # Keep the preceding layers (e.g. ConvNeXt's LayerNorm and Flatten).
        setattr(model, attr, nn.Sequential(*list(original[:linear_idx]), new_head))
    else:  # ResNet
        in_features = original.in_features
        setattr(model, attr, ClassifierHead(in_features, num_classes, hidden, dropout))

    if freeze_backbone:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(attr)

    return model


def split_parameters(model: nn.Module, head_attr: str = "") -> tuple[list, list]:
    """Split trainable parameters into backbone and head groups (discriminative learning rates).

    Args:
        model: model built by :func:`build_model`.
        head_attr: unused; kept for API compatibility.

    Returns:
        ``(backbone_params, head_params)``.
    """
    head_keys = ("fc.", "classifier.")
    head, backbone = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (head if name.startswith(head_keys) else backbone).append(param)
    return backbone, head


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total, trainable and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def last_conv_layer(model: nn.Module) -> nn.Module:
    """Return the last ``Conv2d`` layer of the model.

    Modules are traversed in definition order, which for these architectures matches
    execution order.

    Raises:
        RuntimeError: if the model has no convolutional layer.
    """
    conv = None
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            conv = module
    if conv is None:
        raise RuntimeError("The model has no Conv2d layers")
    return conv


def feature_module(model: nn.Module, arch: str) -> nn.Module:
    """Return the module whose output is the final feature map (the Grad-CAM target).

    ``layer4`` for ResNet; ``features`` for EfficientNet and ConvNeXt. Hooking the whole
    block rather than the last bare ``Conv2d`` captures the activation map after the
    final normalisation and non-linearity, which is what the classifier actually sees.
    """
    if arch.startswith("resnet"):
        return model.layer4
    return model.features
