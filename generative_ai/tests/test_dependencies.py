"""Pytest tests for Member 3 dependency verification and schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from generative_ai.config import MOCK_PREDICTIONS_PATH
from generative_ai.schemas import PredictionInput
from generative_ai.verify_dependencies import verify_dependencies


def test_dependency_verification_runs_without_error() -> None:
    report = verify_dependencies(write_reports=False)
    assert report["readiness_status"] in {
        "READY FOR REAL AI INTEGRATION",
        "READY FOR MOCK DEVELOPMENT ONLY",
        "NOT READY",
    }
    assert report["summary_counts"]["PASS"] > 0


def test_valid_mock_predictions_pass_schema() -> None:
    data = json.loads(MOCK_PREDICTIONS_PATH.read_text(encoding="utf-8"))
    for item in data["valid_examples"]:
        pred = PredictionInput.model_validate(item)
        assert pred.predicted_class in {"glioma", "meningioma", "notumor", "pituitary"}
        assert 0.0 <= pred.tumor_score <= 1.0


def test_invalid_and_contradictory_predictions_rejected() -> None:
    data = json.loads(MOCK_PREDICTIONS_PATH.read_text(encoding="utf-8"))
    for bad in data["invalid_examples"]:
        with pytest.raises(ValidationError):
            PredictionInput.model_validate(bad)


def test_missing_api_key_and_model_id_rejected_in_live_mode() -> None:
    from generative_ai.llm_config import LLMConfigurationError, LLMSettings, validate_live_settings

    no_key = LLMSettings(
        api_key="",
        generator_model="gemini-2.0-flash",
        judge_model="gemini-2.0-flash",
        mock_mode=False,
        temperature=0.1,
        timeout_sec=30.0,
        max_retries=2,
    )
    with pytest.raises(LLMConfigurationError):
        validate_live_settings(no_key, role="generator")

    no_model = LLMSettings(
        api_key="dummy-key-not-real",
        generator_model="",
        judge_model="",
        mock_mode=False,
        temperature=0.1,
        timeout_sec=30.0,
        max_retries=2,
    )
    with pytest.raises(LLMConfigurationError):
        validate_live_settings(no_model, role="generator")
