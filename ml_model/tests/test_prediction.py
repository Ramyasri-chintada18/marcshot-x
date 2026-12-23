"""Pytest suite for inference API using clearly labeled synthetic fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _create_synthetic_checkpoint_and_image(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic untrained checkpoint and synthetic MRI-like PNG for unit testing ONLY."""
    import torch
    from ml_model.config import load_class_mapping, load_preprocessing_config
    from ml_model.models import build_model

    model = build_model("baseline_cnn", num_classes=4)
    ckpt_path = tmp_path / "synthetic_test_model.pth"
    torch.save(
        {
            "architecture": "baseline_cnn",
            "model_state_dict": model.state_dict(),
            "class_mapping": load_class_mapping(),
            "preprocessing_config": load_preprocessing_config(),
            "model_version": "0.0-synthetic-test",
            "selected_threshold": 0.5,
            "dropout": 0.3,
        },
        ckpt_path,
    )

    arr = np.random.default_rng(42).integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    img_path = tmp_path / "synthetic_mri.png"
    Image.fromarray(arr).save(img_path)
    return ckpt_path, img_path


def test_missing_model_weights_raises(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from ml_model.predict import load_model

    with pytest.raises(FileNotFoundError):
        load_model(weights_path=tmp_path / "does_not_exist.pth", device="cpu")


def test_invalid_image_file_raises(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from ml_model.predict import validate_and_load_image

    bad_file = tmp_path / "corrupt.png"
    bad_file.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        validate_and_load_image(bad_file)


def test_predict_image_contract_cpu_synthetic(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from ml_model.predict import load_model, predict_image

    ckpt_path, img_path = _create_synthetic_checkpoint_and_image(tmp_path)
    bundle = load_model(weights_path=ckpt_path, device="cpu")
    result = predict_image(img_path, image_id="SYNTH_001", bundle=bundle)

    required_keys = {
        "image_id",
        "predicted_class",
        "prediction_score",
        "tumor_score",
        "flagged",
        "threshold",
        "class_scores",
        "model_version",
        "review_status",
        "disclaimer",
    }
    assert required_keys.issubset(result.keys())
    assert result["image_id"] == "SYNTH_001"
    assert set(result["class_scores"].keys()) == {"glioma", "meningioma", "notumor", "pituitary"}
    assert sum(result["class_scores"].values()) == pytest.approx(1.0, abs=1e-4)
    assert 0.0 <= result["tumor_score"] <= 1.0
    assert result["predicted_class"] in result["class_scores"]
    assert isinstance(result["flagged"], bool)
    assert result["review_status"] == "pending"
    assert result["mock"] is False
