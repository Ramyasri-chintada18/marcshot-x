"""Reusable inference API for Member 4 (FastAPI backend) and Member 3 (GenAI summary).

Importing this module NEVER triggers training.

Public API:
    - ``load_model(weights_path=None, device="auto")``
    - ``predict_image(image_path, image_id=None, bundle=None, threshold=None, weights_path=None, device="auto")``
    - ``calculate_tumor_score(class_scores)`` (re-exported from ``ml_model.flagging``)
    - ``flag_abnormality(tumor_score, threshold=0.5)`` (re-exported from ``ml_model.flagging``)

Note: Prediction scores are uncalibrated softmax outputs and must NOT be described
as calibrated clinical probabilities unless calibration has been evaluated.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from ml_model.config import (
    DISCLAIMER,
    PRODUCTION_MODEL_WEIGHTS,
    get_api_class_names,
    load_class_mapping,
    load_model_config,
    load_preprocessing_config,
)
from ml_model.flagging import (
    calculate_tumor_score,
    flag_abnormality,
    get_flag_label,
)
from ml_model.models import build_model
from ml_model.utils.device import get_device

SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _build_eval_transform(prep_cfg: dict[str, Any]) -> transforms.Compose:
    """Build deterministic preprocessing transform directly from preprocessing_config."""
    from data_pipeline.preprocessing import LetterboxResize, _get_interpolation

    size = tuple(int(v) for v in prep_cfg["image_size"])
    norm = prep_cfg["normalization"]
    pad_fill = int(prep_cfg.get("padding_fill_value", 0))
    interpolation = _get_interpolation(str(prep_cfg.get("interpolation", "bilinear")))
    return transforms.Compose(
        [
            LetterboxResize(size=size, fill=pad_fill, interpolation=interpolation),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(norm["mean"]), std=list(norm["std"])),
        ]
    )


def validate_and_load_image(image_path: str | Path) -> Image.Image:
    """Validate that an image file exists, is readable, and convert to 3-channel grayscale RGB.

    Does NOT inspect parent folder names or any ground-truth labels.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"MRI image file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(
            f"Unsupported image extension '{path.suffix}'. Supported: {sorted(SUPPORTED_IMAGE_SUFFIXES)}"
        )
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img.load()
            if img.size[0] <= 0 or img.size[1] <= 0:
                raise ValueError(f"Invalid image dimensions: {img.size}")
            return img.convert("L").convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Corrupted or unreadable image file '{path}': {exc}") from exc


def load_model(
    weights_path: str | Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Load the trained model checkpoint and associated configs into an inference bundle.

    Returns a dictionary containing:
        ``model``, ``device``, ``architecture``, ``class_mapping``,
        ``api_classes``, ``preprocessing_config``, ``transform``,
        ``threshold``, ``model_version``, ``weights_path``.
    """
    resolved_weights = Path(weights_path) if weights_path is not None else PRODUCTION_MODEL_WEIGHTS
    if not resolved_weights.is_file():
        raise FileNotFoundError(
            f"Model weights not found at '{resolved_weights}'. "
            "Train and promote a model first (ml_model/train.py -> validate.py -> compare_models.py) "
            "or download approved shared weights into ml_model/weights/brain_mri_model.pth."
        )

    exec_device = get_device(device)
    checkpoint = torch.load(resolved_weights, map_location=exec_device, weights_only=False)

    arch = str(checkpoint["architecture"])
    class_mapping = checkpoint.get("class_mapping") or load_class_mapping()
    # Ensure idx_to_api_key exists even if loading an older checkpoint format
    if "idx_to_api_key" not in class_mapping and "idx_to_class" in class_mapping:
        class_mapping["idx_to_api_key"] = {
            str(k): str(v).lower().replace(" ", "") for k, v in class_mapping["idx_to_class"].items()
        }
    api_classes = get_api_class_names(class_mapping)
    prep_cfg = checkpoint.get("preprocessing_config") or load_preprocessing_config()
    dropout = float(checkpoint.get("dropout", 0.3))

    model = build_model(
        architecture=arch,
        num_classes=len(api_classes),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(exec_device)
    model.eval()

    model_cfg = load_model_config()
    threshold = float(
        checkpoint.get(
            "selected_threshold",
            model_cfg.get("flagging", {}).get("selected_threshold")
            or model_cfg.get("flagging", {}).get("default_threshold_before_tuning", 0.5),
        )
    )
    model_version = str(checkpoint.get("model_version", model_cfg.get("model_version", "1.0")))

    return {
        "model": model,
        "device": exec_device,
        "architecture": arch,
        "class_mapping": class_mapping,
        "api_classes": api_classes,
        "preprocessing_config": prep_cfg,
        "transform": _build_eval_transform(prep_cfg),
        "threshold": threshold,
        "model_version": model_version,
        "weights_path": str(resolved_weights),
    }


def predict_image(
    image_path: str | Path,
    image_id: str | None = None,
    bundle: dict[str, Any] | None = None,
    threshold: float | None = None,
    weights_path: str | Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Run single-image MRI classification and abnormality flagging.

    Args:
        image_path: Path to the MRI image file.
        image_id: Stable identifier (defaults to file stem if omitted).
        bundle: Optional pre-loaded bundle returned by ``load_model()`` (recommended
            for FastAPI startup caching so weights are loaded only once).
        threshold: Optional override; defaults to checkpoint's validation-tuned threshold.
        weights_path: Used only when ``bundle`` is None.
        device: ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.

    Returns:
        Structured JSON-serializable prediction dict ready for Member 3 & Member 4.
    """
    if bundle is None:
        bundle = load_model(weights_path=weights_path, device=device)

    model: torch.nn.Module = bundle["model"]
    exec_device: torch.device = bundle["device"]
    api_classes: list[str] = bundle["api_classes"]
    transform: transforms.Compose = bundle["transform"]
    active_threshold = float(bundle["threshold"] if threshold is None else threshold)

    path = Path(image_path)
    resolved_id = str(image_id) if image_id is not None else path.stem

    rgb_image = validate_and_load_image(path)
    input_tensor = transform(rgb_image).unsqueeze(0).to(exec_device)

    if exec_device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    if exec_device.type == "cuda":
        torch.cuda.synchronize()
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    class_scores = {api_classes[i]: round(float(probs[i]), 6) for i in range(len(api_classes))}
    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    predicted_class = api_classes[pred_idx]
    prediction_score = round(float(probs[pred_idx]), 6)

    tumor_score = round(calculate_tumor_score(class_scores), 6)
    flagged = flag_abnormality(tumor_score, threshold=active_threshold)

    return {
        "image_id": resolved_id,
        "predicted_class": predicted_class,
        "prediction_score": prediction_score,
        "tumor_score": tumor_score,
        "flagged": flagged,
        "flag_label": get_flag_label(flagged),
        "threshold": round(active_threshold, 4),
        "class_scores": class_scores,
        "model_version": bundle["model_version"],
        "architecture": bundle["architecture"],
        "review_status": "pending",
        "inference_time_ms": inference_ms,
        "mock": False,
        "disclaimer": DISCLAIMER,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroAssist AI inference on a single brain MRI image.")
    parser.add_argument("--image", required=True, help="Path to MRI image file.")
    parser.add_argument("--image-id", default=None, help="Optional stable image ID.")
    parser.add_argument("--weights", default=None, help="Optional path to .pth checkpoint.")
    parser.add_argument("--threshold", type=float, default=None, help="Optional flagging threshold override.")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args()

    result = predict_image(
        image_path=args.image,
        image_id=args.image_id,
        threshold=args.threshold,
        weights_path=args.weights,
        device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
