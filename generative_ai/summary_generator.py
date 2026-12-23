"""Preliminary MRI review summary generator for NeuroAssist AI (Member 3)."""

from __future__ import annotations

import time
from typing import Any

from generative_ai.config import LOW_CONFIDENCE_THRESHOLD, MAX_REGENERATION_ATTEMPTS
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.llm_config import LLMSettings, call_gemini_json, load_llm_settings
from generative_ai.prompts import SUMMARY_SYSTEM_PROMPT, build_summary_user_prompt
from generative_ai.schemas import PredictionInput, SummaryResponse
from generative_ai.utils.json_parser import parse_llm_json


def _select_prompt_type(pred: PredictionInput) -> str:
    if pred.prediction_score < LOW_CONFIDENCE_THRESHOLD:
        return "low_confidence"
    if not pred.flagged:
        return "unflagged"
    return "flagged"


def _build_mock_summary(pred: PredictionInput, prompt_type: str) -> str:
    pct = round(pred.prediction_score * 100.0)
    tumor_pct = round(pred.tumor_score * 100.0)
    thr_pct = round(pred.threshold * 100.0)
    cls_label = "No Tumor" if pred.predicted_class == "notumor" else pred.predicted_class.capitalize()
    if prompt_type == "unflagged":
        return (
            f"The model did not flag this MRI image ({pred.image_id}) under the configured threshold "
            f"({thr_pct}%). {cls_label} was the highest-scoring category with a model prediction score "
            f"of {pct}% (combined tumor score {tumor_pct}%). This does not exclude other abnormalities. "
            "Radiologist verification remains necessary."
        )
    if prompt_type == "low_confidence":
        flag_text = "flagged" if pred.flagged else "did not flag"
        return (
            f"The model {flag_text} this MRI image ({pred.image_id}) relative to the {thr_pct}% threshold, "
            f"with relatively low confidence. {cls_label} was the highest-scoring category at a model "
            f"prediction score of {pct}% (combined tumor score {tumor_pct}%). Results are uncertain and "
            "preliminary, requiring qualified radiologist verification."
        )
    return (
        f"The model flagged this MRI image ({pred.image_id}) for further review under the {thr_pct}% "
        f"threshold. {cls_label} was the highest-scoring category with a model prediction score of {pct}% "
        f"(combined tumor score {tumor_pct}%). This result is preliminary and requires qualified "
        "radiologist verification."
    )


def _sanitized_prediction_dict(pred: PredictionInput) -> dict[str, Any]:
    return {
        "image_id": pred.image_id,
        "predicted_class": pred.predicted_class,
        "prediction_score": round(pred.prediction_score, 4),
        "prediction_score_percent": round(pred.prediction_score * 100.0, 1),
        "tumor_score": round(pred.tumor_score, 4),
        "tumor_score_percent": round(pred.tumor_score * 100.0, 1),
        "flagged": pred.flagged,
        "threshold": round(pred.threshold, 4),
        "threshold_percent": round(pred.threshold * 100.0, 1),
        "class_scores": {k: round(v, 4) for k, v in pred.class_scores.items()},
        "model_version": pred.model_version,
    }


def generate_summary(
    prediction_data: dict[str, Any] | PredictionInput,
    settings: LLMSettings | None = None,
    client: Any | None = None,
    max_regenerations: int = MAX_REGENERATION_ATTEMPTS,
) -> dict[str, Any]:
    pred = prediction_data if isinstance(prediction_data, PredictionInput) else PredictionInput.model_validate(prediction_data)
    if settings is None:
        settings = load_llm_settings()

    prompt_type = _select_prompt_type(pred)
    sanitized = _sanitized_prediction_dict(pred)
    t0 = time.perf_counter()
    attempts_allowed = 1 + max(0, int(max_regenerations))
    rejected_drafts: list[str] = []
    feedback: list[str] | None = None
    final_summary = ""
    final_check: dict[str, Any] = {}
    model_used = "mock-template-v1"
    is_mock = settings.mock_mode or pred.mock
    regeneration_attempts = 0

    for attempt_idx in range(attempts_allowed):
        if attempt_idx > 0:
            regeneration_attempts += 1
        if settings.mock_mode:
            candidate_text = _build_mock_summary(pred, prompt_type)
            model_used = "mock-template-v1"
            is_mock = True
        else:
            user_prompt = build_summary_user_prompt(sanitized, prompt_type=prompt_type, regeneration_feedback=feedback)
            raw_text, model_used = call_gemini_json(
                system_instruction=SUMMARY_SYSTEM_PROMPT,
                user_content=user_prompt,
                role="generator",
                settings=settings,
                client=client,
            )
            parsed = parse_llm_json(raw_text)
            candidate_text = str(parsed.get("summary", "")).strip()
            if not candidate_text:
                raise ValueError("LLM generator returned JSON missing non-empty 'summary' key.")

        check = check_factual_consistency(pred, candidate_text)
        final_summary = candidate_text
        final_check = check
        if check["passed"]:
            break
        rejected_drafts.append(candidate_text)
        feedback = list(check["issues"])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    blocked = not bool(final_check.get("passed", False))
    return SummaryResponse(
        image_id=pred.image_id,
        summary=final_summary,
        predicted_class=pred.predicted_class,
        prediction_score=round(pred.prediction_score, 6),
        tumor_score=round(pred.tumor_score, 6),
        flagged=pred.flagged,
        threshold=round(pred.threshold, 4),
        review_status="manual_review_required" if blocked else "pending",
        human_review_required=True,
        blocked=blocked,
        regeneration_attempts=regeneration_attempts,
        prompt_type=prompt_type,
        factual_check=final_check,
        rejected_drafts=rejected_drafts,
        model_used=model_used,
        generation_time_ms=elapsed_ms,
        mock=is_mock,
    ).model_dump()
