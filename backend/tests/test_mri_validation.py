"""Tests for non-MRI upload validation and nested shared config parsing."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from backend.config import get_settings
from backend.routes.patient_routes import _validate_mri_image_content
from backend.utils.exceptions import InvalidInputError


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_accepts_grayscale_mri_like_image():
    yy, xx = np.mgrid[0:224, 0:224]
    dist = np.sqrt((xx - 112) ** 2 + (yy - 112) ** 2)
    gray = np.clip(145.0 - (dist ** 1.3) * 0.35, 0, 220)
    gray[dist > 92] = 0
    rgb = np.stack([gray, gray, gray], axis=-1)
    _validate_mri_image_content(_png_bytes(rgb))


def test_rejects_colorful_screenshot_or_photo():
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    img[:, :112] = [20, 120, 240]
    img[:, 112:] = [230, 50, 60]
    with pytest.raises(InvalidInputError, match="color"):
        _validate_mri_image_content(_png_bytes(img))


def test_rejects_mri_with_small_colored_heatmap_overlay():
    yy, xx = np.mgrid[0:224, 0:224]
    dist = np.sqrt((xx - 112) ** 2 + (yy - 112) ** 2)
    gray = np.clip(145.0 - (dist ** 1.3) * 0.35, 0, 220)
    gray[dist > 75] = 0
    rgb = np.stack([gray, gray, gray], axis=-1)
    # Paint a small red/yellow heatmap blob (<5% of full image, >1.5% of foreground)
    blob = (xx - 110) ** 2 + (yy - 110) ** 2 <= 18 ** 2
    rgb[blob] = [245, 65, 25]
    with pytest.raises(InvalidInputError, match="color|heatmap"):
        _validate_mri_image_content(_png_bytes(rgb))


def test_rejects_qr_code_binary_image():
    rng = np.random.default_rng(7)
    qr = rng.choice([0, 255], size=(28, 28)).repeat(8, axis=0).repeat(8, axis=1)
    rgb = np.stack([qr, qr, qr], axis=-1)
    with pytest.raises(InvalidInputError):
        _validate_mri_image_content(_png_bytes(rgb))


def test_rejects_bright_white_document():
    doc = np.full((224, 224, 3), 255, dtype=np.uint8)
    doc[40:180, 40:180] = 120
    with pytest.raises(InvalidInputError, match="document|screenshot|QR"):
        _validate_mri_image_content(_png_bytes(doc))


def test_rejects_tiny_and_corrupted_images():
    tiny = np.full((32, 32, 3), 120, dtype=np.uint8)
    with pytest.raises(InvalidInputError, match="too small"):
        _validate_mri_image_content(_png_bytes(tiny))
    with pytest.raises(InvalidInputError, match="valid or readable"):
        _validate_mri_image_content(b"not-a-valid-png")


def test_preprocessing_config_flattens_nested_normalization():
    settings = get_settings()
    prep = settings.get_preprocessing_config()
    assert prep["channels"] == 3
    assert prep["normalize_mean"] == [0.485, 0.456, 0.406]
    assert prep["normalize_std"] == [0.229, 0.224, 0.225]
    cls_map = settings.get_class_mapping()
    assert set(cls_map.keys()) == {"0", "1", "2", "3"}
    assert set(cls_map.values()) == {"glioma", "meningioma", "notumor", "pituitary"}
