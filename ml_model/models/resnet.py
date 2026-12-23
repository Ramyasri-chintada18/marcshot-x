"""ResNet18 classifier for NeuroAssist AI brain MRI classification.

By default, trains strictly from scratch (`pretrained=False`) to comply with
organizer-data-only challenge rules. External ImageNet weights are blocked unless
explicitly authorized via `pretrained=True, pretrained_allowed=True`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class BrainMRIResNet18(nn.Module):
    """Torchvision ResNet18 adapted for 4-class brain MRI classification."""

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = False,
        pretrained_allowed: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if pretrained and not pretrained_allowed:
            raise PermissionError(
                "Pretrained ImageNet weights are disabled by default to strictly use "
                "the organizer-provided dataset only. Set pretrained_allowed=True ONLY "
                "if external pretrained weights are explicitly permitted by challenge rules."
            )

        self.num_classes = num_classes
        self.pretrained = bool(pretrained)
        self.architecture_name = "resnet18"

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits of shape ``(batch_size, num_classes)``."""
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Freeze all convolutional backbone parameters (keep classifier trainable)."""
        for name, param in self.backbone.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze all backbone parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def unfreeze_last_n_stages(self, n_stages: int = 1) -> None:
        """Unfreeze the classifier plus the last ``n_stages`` residual stages (1..4)."""
        self.freeze_backbone()
        stages = [self.backbone.layer1, self.backbone.layer2, self.backbone.layer3, self.backbone.layer4]
        for stage in stages[max(0, 4 - n_stages) :]:
            for param in stage.parameters():
                param.requires_grad = True

    def get_gradcam_target_layers(self) -> list[nn.Module]:
        """Target the last residual block convolution (`layer4[-1].conv2`) for Grad-CAM."""
        return [self.backbone.layer4[-1].conv2]
