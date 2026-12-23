"""Reusable cross-member AI integration test suite (Members 1 -> 2 -> 3).

Does NOT touch backend/ or frontend/, does NOT trigger training, and does NOT
make paid Groq API calls.

Run:
    python -m pytest project_audit/test_ai_integration.py -v -rs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.data_loader import BrainMRIDataset
from data_pipeline.preprocessing import get_eval_transforms
from generative_ai.evaluation_pipeline import run_summary_evaluation
from generative_ai.llm_config import LLMAPIError, LLMSettings
from generative_ai.schemas import PredictionInput
from ml_model.config import PRODUCTION_MODEL_WEIGHTS, VAL_CSV, load_class_mapping, load_preprocessing_config
from ml_model.gradcam import generate_gradcam
from ml_model.models import build_model
from ml_model.predict import load_model, predict_image, validate_and_load_image


def _make_temp_checkpoint(tmp_path: Path) -> Path:
    """Create a clearly labeled SYNTHETIC untrained checkpoint for contract testing ONLY."""
    model = build_model("baseline_cnn", num_classes=4)
    ckpt_path = tmp_path / "synthetic_integration_model.pth"
    torch.save(
        {
            "architecture": "baseline_cnn",
            "model_state_dict": model.state_dict(),
            "class_mapping": load_class_mapping(),
            "preprocessing_config": load_preprocessing_config(),
            "model_version": "0.0-synthetic-integration",
            "selected_threshold": 0.5,
            "dropout": 0.3,
        },
        ckpt_path,
    )
    return ckpt_path


def test_dataset_to_model_integration_real_validation_slice() -> None:
    """Member 1 real validation image flows through DataLoader -> Member 2 models."""
    ds = BrainMRIDataset(manifest_csv=VAL_CSV, transform=get_eval_transforms(), root_dir=ROOT, use_processed=True)
    sample = ds[0]
    x = sample["image"].unsqueeze(0)
    assert x.shape == (1, 3, 224, 224)
    assert torch.isfinite(x).all()

    cnn = build_model("baseline_cnn", num_classes=4).eval()
    res = build_model("resnet18", num_classes=4, pretrained=False).eval()
    with torch.no_grad():
        assert cnn(x).shape == (1, 4)
        assert res(x).shape == (1, 4)


def test_model_to_gradcam_and_member3_schema_integration(tmp_path: Path) -> None:
    """Synthetic checkpoint verifies full M1->M2->GradCAM->M3 schema contract."""
    val_df = pd.read_csv(VAL_CSV)
    img_path = ROOT / str(val_df.iloc[0]["processed_path"])
    ckpt_path = _make_temp_checkpoint(tmp_path)

    bundle = load_model(weights_path=ckpt_path, device="cpu")
    pred = predict_image(img_path, image_id=str(val_df.iloc[0]["image_id"]), bundle=bundle)

    # Validate Member 2 output directly against Member 3's Pydantic schema
    validated = PredictionInput.model_validate(pred)
    assert validated.predicted_class in {"glioma", "meningioma", "notumor", "pituitary"}
    assert abs(sum(validated.class_scores.values()) - 1.0) <= 0.02

    # Grad-CAM on real MRI slice preserves original bytes
    orig_bytes = img_path.read_bytes()
    cam_out = tmp_path / "integration_gradcam.png"
    cam_res = generate_gradcam(img_path, output_path=cam_out, bundle=bundle)
    assert cam_out.is_file() and cam_out.stat().st_size > 0
    assert img_path.read_bytes() == orig_bytes
    assert "attention" in cam_res["disclaimer"].lower()

    # Summary + factual + hallucination + judge integration (mock mode explicitly labeled)
    mock_settings = LLMSettings(
        api_key="",
        generator_model="",
        judge_model="",
        mock_mode=True,
        temperature=0.1,
        timeout_sec=10.0,
        max_retries=1,
        provider="groq",
    )
    e2e = run_summary_evaluation(pred, settings=mock_settings, use_llm_hallucination_audit=False)
    assert e2e["mock"] is True
    assert e2e["human_review_required"] is True
    assert e2e["judge"]["max_score"] == 25


def test_error_handling_missing_checkpoint_and_invalid_image(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(weights_path=tmp_path / "missing.pth", device="cpu")

    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        validate_and_load_image(bad_img)


def test_groq_failure_and_rate_limit_never_fall_back_to_mock() -> None:
    sample_pred = {
        "image_id": "SYNTH_ERR_TEST",
        "predicted_class": "glioma",
        "prediction_score": 0.9,
        "tumor_score": 0.95,
        "flagged": True,
        "threshold": 0.5,
        "class_scores": {"glioma": 0.9, "meningioma": 0.03, "notumor": 0.05, "pituitary": 0.02},
        "model_version": "mock-1.0",
        "mock": True,
    }
    live_groq = LLMSettings(
        api_key="test-placeholder-key-not-real",
        generator_model="openai/gpt-oss-120b",
        judge_model="openai/gpt-oss-120b",
        mock_mode=False,
        temperature=0.1,
        timeout_sec=5.0,
        max_retries=1,
        provider="groq",
    )
    with patch("generative_ai.summary_generator.call_gemini_json", side_effect=LLMAPIError("429 rate limit")):
        with pytest.raises(LLMAPIError):
            run_summary_evaluation(sample_pred, settings=live_groq, use_llm_hallucination_audit=False)


def test_real_trained_checkpoint_smoke() -> None:
    if not PRODUCTION_MODEL_WEIGHTS.is_file():
        pytest.skip("Real trained weights (ml_model/weights/brain_mri_model.pth) not yet extracted from Colab/Kaggle.")

    bundle = load_model(weights_path=PRODUCTION_MODEL_WEIGHTS, device="cpu")
    val_df = pd.read_csv(VAL_CSV)
    for cls_name in ("Glioma", "Meningioma", "No Tumor", "Pituitary"):
        row = val_df[val_df["canonical_class"] == cls_name].iloc[0]
        pred = predict_image(ROOT / str(row["processed_path"]), image_id=str(row["image_id"]), bundle=bundle)
        assert pred["mock"] is False
        PredictionInput.model_validate(pred)
