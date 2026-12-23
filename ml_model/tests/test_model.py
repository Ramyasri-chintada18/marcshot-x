"""Pytest suite for BaselineCNN and BrainMRIResNet18 using synthetic tensor fixtures."""

from __future__ import annotations

import pytest


def test_baseline_cnn_forward_shape_cpu() -> None:
    torch = pytest.importorskip("torch")
    from ml_model.models import build_model, get_gradcam_target_layers

    model = build_model("baseline_cnn", num_classes=4)
    model.eval()
    synthetic_batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(synthetic_batch)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()
    assert len(get_gradcam_target_layers(model)) == 1


def test_resnet18_scratch_forward_shape_cpu() -> None:
    torch = pytest.importorskip("torch")
    from ml_model.models import build_model, get_gradcam_target_layers

    model = build_model("resnet18", num_classes=4, pretrained=False)
    model.eval()
    synthetic_batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(synthetic_batch)
    assert logits.shape == (2, 4)
    assert torch.isfinite(logits).all()
    assert len(get_gradcam_target_layers(model)) == 1


def test_resnet18_blocks_unauthorized_pretrained_weights() -> None:
    pytest.importorskip("torch")
    from ml_model.models import build_model

    with pytest.raises(PermissionError):
        build_model("resnet18", num_classes=4, pretrained=True, pretrained_allowed=False)


def test_resnet18_freeze_and_unfreeze() -> None:
    pytest.importorskip("torch")
    from ml_model.models import BrainMRIResNet18

    model = BrainMRIResNet18(num_classes=4, pretrained=False)
    model.freeze_backbone()
    trainable_frozen = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all("fc." in n for n in trainable_frozen)
    model.unfreeze_backbone()
    assert all(p.requires_grad for p in model.parameters())
