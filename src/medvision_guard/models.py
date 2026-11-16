"""Unified medical vision backbone factory with MC Dropout support and Grad-CAM target layers."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from .configs import SUPPORTED_ARCHS
from .paths import configure_local_caches


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    dropout_p: float = 0.25,
) -> nn.Module:
    """Instantiate a supported backbone with a unified Dropout + Linear classification head."""
    configure_local_caches()
    key = arch.lower().strip()
    if key not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture '{arch}'. Supported: {SUPPORTED_ARCHS}")

    if key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
        return model

    if key == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
        return model

    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_features, num_classes))
    return model


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final spatial feature layer used for Grad-CAM visualization."""
    key = arch.lower().strip()
    if key == "resnet50":
        return model.layer4[-1]
    if key == "densenet121":
        # Hook denseblock4 instead of norm5 to avoid torchvision's subsequent inplace F.relu(features).
        return model.features.denseblock4
    if key == "convnext_tiny":
        return model.features[-1][-1]
    raise ValueError(f"Unsupported architecture '{arch}'. Supported: {SUPPORTED_ARCHS}")


def set_mc_dropout_mode(model: nn.Module, enabled: bool) -> None:
    """Keep BatchNorm/LayerNorm in eval mode while optionally activating Dropout layers."""
    model.eval()
    if not enabled:
        return
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
