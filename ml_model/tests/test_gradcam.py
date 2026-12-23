"""Pytest suite for Grad-CAM generation using clearly labeled synthetic fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def test_gradcam_generation_cpu_synthetic(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from ml_model.config import load_class_mapping, load_preprocessing_config
    from ml_model.gradcam import generate_gradcam
    from ml_model.models import build_model
    from ml_model.predict import load_model

    model = build_model("baseline_cnn", num_classes=4)
    ckpt_path = tmp_path / "synthetic_cam_model.pth"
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

    arr = np.random.default_rng(7).integers(0, 255, size=(180, 150, 3), dtype=np.uint8)
    img_path = tmp_path / "synthetic_mri.png"
    Image.fromarray(arr).save(img_path)
    orig_bytes = img_path.read_bytes()

    out_path = tmp_path / "heatmaps" / "synthetic_gradcam.png"
    bundle = load_model(weights_path=ckpt_path, device="cpu")
    res = generate_gradcam(img_path, output_path=out_path, bundle=bundle)

    assert out_path.is_file()
    assert out_path.stat().st_size > 0
    assert res["original_dimensions"] == [150, 180]
    assert res["predicted_class"] in {"glioma", "meningioma", "notumor", "pituitary"}
    # Original image must remain untouched
    assert img_path.read_bytes() == orig_bytes
