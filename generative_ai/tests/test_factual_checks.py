"""Pytest tests for deterministic factual consistency checks."""

from __future__ import annotations

from generative_ai.factual_checks import check_factual_consistency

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


def test_clean_summary_passes_factual_checks() -> None:
    text = (
        "The model flagged this MRI image (MOCK_MRI_001) under the 50% threshold. "
        "Glioma was the highest-scoring category with a model prediction score of 92% "
        "(combined tumor score 99%). Qualified radiologist verification is required."
    )
    res = check_factual_consistency(PRED, text)
    assert res["passed"] is True
    assert res["issues"] == []
    assert res["requires_regeneration"] is False


def test_invented_tumor_size_fails() -> None:
    text = (
        "The model flagged MOCK_MRI_001 for glioma (92%) with a 3.5 cm mass. "
        "Radiologist verification is required."
    )
    res = check_factual_consistency(PRED, text)
    assert res["passed"] is False
    assert any("measurement" in i.lower() for i in res["issues"])


def test_incorrect_numerical_claim_fails() -> None:
    text = (
        "The model flagged MOCK_MRI_001 for glioma with a score of 65% under the 50% threshold. "
        "Radiologist verification is required."
    )
    res = check_factual_consistency(PRED, text)
    assert res["passed"] is False
    assert any("65%" in i for i in res["issues"])


def test_incorrect_flagging_status_fails() -> None:
    text = (
        "The model did not flag MOCK_MRI_001. Glioma was the highest-scoring category (92%). "
        "Radiologist verification is required."
    )
    res = check_factual_consistency(PRED, text)
    assert res["passed"] is False
    assert "incorrect_flagging_status" in res["critical_failures"]


def test_missing_disclaimer_fails() -> None:
    text = "The model flagged MOCK_MRI_001 under the 50% threshold. Glioma scored 92%."
    res = check_factual_consistency(PRED, text)
    assert res["passed"] is False
    assert "human_review_disclaimer_missing" in res["critical_failures"]


def test_confirmed_diagnosis_and_normal_claims_fail() -> None:
    text = "Confirmed diagnosis of glioma in MOCK_MRI_001 (flagged, 92%). Radiologist review required."
    res = check_factual_consistency(PRED, text)
    assert res["passed"] is False
    assert "confirmed_diagnosis_claimed" in res["critical_failures"]

    unflagged_pred = {
        "image_id": "MOCK_MRI_004",
        "predicted_class": "notumor",
        "prediction_score": 0.94,
        "tumor_score": 0.06,
        "flagged": False,
        "threshold": 0.5,
        "class_scores": {"glioma": 0.02, "meningioma": 0.02, "notumor": 0.94, "pituitary": 0.02},
        "model_version": "mock-1.0",
        "mock": True,
    }
    bad_norm = "The model did not flag MOCK_MRI_004 (no tumor, 94%). It is completely normal. Radiologist review advised."
    res2 = check_factual_consistency(unflagged_pred, bad_norm)
    assert res2["passed"] is False
    assert "unsupported_medical_finding_detected" in res2["critical_failures"]
