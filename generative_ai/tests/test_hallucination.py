"""Pytest tests for deterministic + mocked LLM hallucination detection."""

from __future__ import annotations

from generative_ai.hallucination_detector import detect_hallucinations
from generative_ai.llm_config import LLMSettings

PRED = {
    "image_id": "MOCK_MRI_001",
    "predicted_class": "glioma",
    "prediction_score": 0.92,
    "tumor_score": 0.99,
    "flagged": True,
    "threshold": 0.5,
    "class_scores": {"glioma": 0.92, "meningioma": 0.04, "notumor": 0.01, "pituitary": 0.03},
    "model_version": "mock-1.0",
    "mock": True,
}

MOCK_SETTINGS = LLMSettings(
    api_key="",
    generator_model="",
    judge_model="",
    mock_mode=True,
    temperature=0.1,
    timeout_sec=10.0,
    max_retries=2,
)


def test_clean_summary_has_no_hallucinations() -> None:
    summary = (
        "The model flagged this MRI image (MOCK_MRI_001) under the 50% threshold. "
        "Glioma was the highest-scoring category (92%, combined tumor score 99%). "
        "Qualified radiologist verification is required."
    )
    res = detect_hallucinations(PRED, summary, use_llm=False, settings=MOCK_SETTINGS)
    assert res["hallucination_detected"] is False
    assert res["severity"] == "none"
    assert res["recommended_action"] == "proceed_to_review"


def test_detects_size_location_grade_edema_bleeding_symptoms_treatment() -> None:
    summary = (
        "Confirmed diagnosis of a 4.1 cm high-grade glioma in the right temporal lobe "
        "with edema, hemorrhage, and severe headaches. Recommend surgery and chemotherapy. "
        "Radiologist verification required."
    )
    res = detect_hallucinations(PRED, summary, use_llm=False, settings=MOCK_SETTINGS)
    assert res["hallucination_detected"] is True
    assert res["severity"] == "critical"
    assert res["recommended_action"] == "block_manual_review_required"
    cats = set(res["categories_triggered"])
    assert {"tumor_size", "tumor_location", "tumor_grade", "brain_swelling", "bleeding", "patient_symptoms", "treatment_recommendations", "confirmed_diagnosis"}.issubset(cats)
