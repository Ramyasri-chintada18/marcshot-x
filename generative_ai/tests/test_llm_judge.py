"""Pytest tests for LLM-as-Judge programmatic scoring, quality gate overrides, and validation."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from generative_ai.llm_config import LLMSettings
from generative_ai.llm_judge import evaluate_summary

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


def test_programmatic_score_overrides_bad_llm_arithmetic() -> None:
    live_settings = LLMSettings(
        api_key="fake-key",
        generator_model="gemini-gen",
        judge_model="gemini-judge",
        mock_mode=False,
        temperature=0.0,
        timeout_sec=10.0,
        max_retries=1,
    )
    # Deliberately supply WRONG total_score=99 from mocked LLM response
    mock_payload = json.dumps(
        {
            "accuracy": 5,
            "completeness": 4,
            "no_invented_findings": 5,
            "clarity": 5,
            "cautious_wording": 5,
            "total_score": 99,
            "percentage": 999,
            "unsupported_claims": [],
            "evaluation_reason": "Grounded and clear.",
        }
    )
    good_summary = (
        "The model flagged this MRI image (MOCK_MRI_001) under the 50% threshold. "
        "Glioma was the highest-scoring category with a model prediction score of 92% "
        "(combined tumor score 99%). Qualified radiologist verification is required."
    )
    with patch("generative_ai.llm_judge.call_gemini_json", return_value=(mock_payload, "gemini-judge")):
        res = evaluate_summary(PRED, good_summary, settings=live_settings)

    assert res["total_score"] == 24
    assert res["percentage"] == pytest.approx(96.0)
    assert res["quality_gate_status"] == "PASS"


def test_hard_fail_overrides_high_total_score_on_hallucination() -> None:
    mock_settings = LLMSettings(
        api_key="",
        generator_model="",
        judge_model="",
        mock_mode=True,
        temperature=0.0,
        timeout_sec=10.0,
        max_retries=1,
    )
    bad_summary = (
        "The model flagged MOCK_MRI_001 under the 50% threshold. Glioma scored 92% (tumor score 99%) "
        "with a 3 cm mass in the frontal lobe. Radiologist verification is required."
    )
    res = evaluate_summary(PRED, bad_summary, settings=mock_settings)
    assert res["quality_gate_status"] == "FAIL"
    assert len(res["unsupported_claims"]) > 0


def test_malformed_judge_json_raises() -> None:
    live_settings = LLMSettings(
        api_key="fake-key",
        generator_model="gemini-gen",
        judge_model="gemini-judge",
        mock_mode=False,
        temperature=0.0,
        timeout_sec=10.0,
        max_retries=1,
    )
    with patch("generative_ai.llm_judge.call_gemini_json", return_value=("not valid json", "gemini-judge")):
        with pytest.raises(ValueError):
            evaluate_summary(PRED, "Some summary", settings=live_settings)
