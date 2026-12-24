"""Model architectures for NeuroAssist AI (Baseline CNN & ResNet18)."""

from __future__ import annotations

import torch.nn as nn

from ml_model.models.cnn import BaselineCNN

try:
    from ml_model.models.resnet import BrainMRIResNet18
except ImportError:
    BrainMRIResNet18 = None  # type: ignore[assignment,misc]


def build_model(
    architecture: str,
    num_classes: int = 4,
    pretrained: bool = False,
    pretrained_allowed: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate a supported architecture returning raw 4-class logits."""
    key = architecture.strip().lower()
    if key in {"baseline_cnn", "cnn"}:
        return BaselineCNN(num_classes=num_classes, dropout=dropout)
    if key in {"resnet18", "resnet"}:
        if BrainMRIResNet18 is None:
            raise ImportError(
                "torchvision is required for ResNet18. Install torchvision to use architecture='resnet18'."
            )
        return BrainMRIResNet18(
            num_classes=num_classes,
            pretrained=pretrained,
            pretrained_allowed=pretrained_allowed,
            dropout=dropout,
        )
    raise ValueError(
        f"Unsupported architecture '{architecture}'. Choose from ['baseline_cnn', 'resnet18']."
    )


def get_gradcam_target_layers(model: nn.Module) -> list[nn.Module]:
    """Return the final convolutional target layer(s) for Grad-CAM visualization."""
    if hasattr(model, "get_gradcam_target_layers"):
        return model.get_gradcam_target_layers()
    raise TypeError(
        f"Model {type(model).__name__} does not define get_gradcam_target_layers()."
    )


__all__ = ["BaselineCNN", "BrainMRIResNet18", "build_model", "get_gradcam_target_layers"]
