"""Pytest tests for summary generation (mock mode, mocked live API, regeneration, error handling)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from generative_ai.config import MOCK_PREDICTIONS_PATH
from generative_ai.evaluation_pipeline import run_summary_evaluation
from generative_ai.llm_config import LLMAPIError, LLMSettings
from generative_ai.summary_generator import generate_summary


def _load_examples() -> list[dict]:
    return json.loads(MOCK_PREDICTIONS_PATH.read_text(encoding="utf-8"))["valid_examples"]


def _mock_settings(mock_mode: bool = True) -> LLMSettings:
    return LLMSettings(
        api_key="" if mock_mode else "fake-test-key",
        generator_model="gemini-test-gen",
        judge_model="gemini-test-judge",
        mock_mode=mock_mode,
        temperature=0.1,
        timeout_sec=10.0,
        max_retries=2,
    )


def test_flagged_unflagged_and_low_confidence_mock_summaries() -> None:
    examples = _load_examples()
    flagged_res = generate_summary(examples[0], settings=_mock_settings(True))
    low_conf_res = generate_summary(examples[1], settings=_mock_settings(True))
    unflagged_res = generate_summary(examples[3], settings=_mock_settings(True))

    assert flagged_res["mock"] is True
    assert flagged_res["prompt_type"] == "flagged"
    assert flagged_res["blocked"] is False
    assert "flagged" in flagged_res["summary"].lower()

    assert low_conf_res["prompt_type"] == "low_confidence"
    assert "low confidence" in low_conf_res["summary"].lower()

    assert unflagged_res["prompt_type"] == "unflagged"
    assert "did not flag" in unflagged_res["summary"].lower()
    assert "does not exclude other abnormalities" in unflagged_res["summary"].lower()


def test_live_mode_regeneration_fixes_failed_first_draft() -> None:
    sample = _load_examples()[0]
    bad_draft = json.dumps({"summary": "Confirmed diagnosis of a 3 cm glioma in the left frontal lobe."})
    good_draft = json.dumps(
        {
            "summary": (
                "The model flagged this MRI image (MOCK_MRI_001) under the 50% threshold. "
                "Glioma was the highest-scoring category with a model prediction score of 92% "
                "(combined tumor score 99%). Qualified radiologist verification is required."
            )
        }
    )

    with patch("generative_ai.summary_generator.call_gemini_json") as mock_call:
        mock_call.side_effect = [(bad_draft, "gemini-test-gen"), (good_draft, "gemini-test-gen")]
        res = generate_summary(sample, settings=_mock_settings(False), max_regenerations=1)

    assert mock_call.call_count == 2
    assert res["regeneration_attempts"] == 1
    assert res["blocked"] is False
    assert len(res["rejected_drafts"]) == 1
    assert res["mock"] is True  # Input itself is marked mock=True


def test_live_mode_api_failure_does_not_fall_back_to_mock() -> None:
    sample = _load_examples()[0]
    with patch("generative_ai.summary_generator.call_gemini_json", side_effect=LLMAPIError("429 rate limit")):
        with pytest.raises(LLMAPIError):
            generate_summary(sample, settings=_mock_settings(False))


def test_backend_combined_helper_is_json_serializable() -> None:
    sample = _load_examples()[0]
    res = run_summary_evaluation(sample, settings=_mock_settings(True))
    dumped = json.dumps(res)
    assert "summary_output" in dumped
    assert "judge" in dumped
    assert res["human_review_required"] is True
