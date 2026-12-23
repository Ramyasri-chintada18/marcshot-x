"""LLM-as-Judge evaluator and summary quality gate for NeuroAssist AI (Member 3)."""

from __future__ import annotations

import time
from typing import Any

from generative_ai.config import QUALITY_PASS_MIN_SCORE, QUALITY_REVISE_MIN_SCORE, load_rubric
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.hallucination_detector import detect_hallucinations
from generative_ai.llm_config import LLMSettings, call_gemini_json, load_llm_settings
from generative_ai.prompts import JUDGE_SYSTEM_PROMPT, build_judge_user_prompt
from generative_ai.schemas import JudgeResult, PredictionInput
from generative_ai.utils.json_parser import parse_llm_json

HARD_FAIL_CODES = {
    "unsupported_medical_finding_detected",
    "incorrect_predicted_class",
    "incorrect_flagging_status",
    "materially_incorrect_numerical_score",
    "confirmed_diagnosis_claimed",
    "human_review_disclaimer_missing",
}


def apply_quality_gate(
    total_score: int,
    factual_check: dict[str, Any],
    unsupported_claims: list[str],
    pass_min: int = QUALITY_PASS_MIN_SCORE,
    revise_min: int = QUALITY_REVISE_MIN_SCORE,
) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if unsupported_claims:
        reasons.append("Unsupported medical finding(s) detected.")
    for code in factual_check.get("critical_failures", []):
        if code in HARD_FAIL_CODES:
            reasons.append(f"Hard-fail condition triggered: {code}.")
    if reasons:
        return "FAIL", reasons
    if total_score >= pass_min:
        return "PASS", [f"Total score {total_score}/25 meets automated screening threshold (>= {pass_min})."]
    if total_score >= revise_min:
        return "REVISE", [f"Total score {total_score}/25 falls in revision band ({revise_min}-{pass_min - 1})."]
    return "FAIL", [f"Total score {total_score}/25 below minimum acceptable threshold ({revise_min})."]


def _mock_judge_scores(
    pred: PredictionInput,
    summary: str,
    factual_check: dict[str, Any],
    hallucination_report: dict[str, Any],
) -> dict[str, Any]:
    checks = factual_check.get("checks", {})
    word_count = len((summary or "").split())
    accuracy = 5
    if not checks.get("predicted_class_present", True) or not checks.get("no_wrong_primary_class", True):
        accuracy = 0
    elif not checks.get("flagging_status_correct", True):
        accuracy = 1
    elif not checks.get("numerical_scores_consistent", True):
        accuracy = 2
    completeness = 5
    if not checks.get("has_human_review_disclaimer", True):
        completeness -= 2
    if not checks.get("predicted_class_present", True):
        completeness -= 1
    if not checks.get("flagging_status_correct", True):
        completeness -= 1
    if "%" not in summary and "0." not in summary:
        completeness -= 1
    completeness = max(0, completeness)
    n_unsup = len(hallucination_report.get("unsupported_claims", []))
    no_invented = 5 if n_unsup == 0 else (2 if n_unsup == 1 else 0)
    clarity = 5 if 30 <= word_count <= 95 else (3 if word_count >= 10 else 0)
    cautious = 5
    if not checks.get("no_confirmed_diagnosis", True) or not checks.get("no_guaranteed_normal_claim", True):
        cautious = 0
    elif not checks.get("has_human_review_disclaimer", True) or not checks.get("no_treatment_recommendation", True):
        cautious = 1
    unsupported = list(hallucination_report.get("unsupported_claims", []))
    reason = "MOCK deterministic evaluation: " + (
        "No factual issues detected." if factual_check["passed"] and not unsupported else "; ".join(factual_check["issues"] + unsupported)
    )
    return {
        "accuracy": accuracy,
        "completeness": completeness,
        "no_invented_findings": no_invented,
        "clarity": clarity,
        "cautious_wording": cautious,
        "unsupported_claims": unsupported,
        "evaluation_reason": reason,
    }


def evaluate_summary(
    prediction_data: dict[str, Any] | PredictionInput,
    summary: str,
    rubric: dict[str, Any] | None = None,
    settings: LLMSettings | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    pred = prediction_data if isinstance(prediction_data, PredictionInput) else PredictionInput.model_validate(prediction_data)
    if rubric is None:
        rubric = load_rubric()
    if settings is None:
        settings = load_llm_settings()

    t0 = time.perf_counter()
    factual_check = check_factual_consistency(pred, summary)

    if settings.mock_mode:
        hal = detect_hallucinations(pred, summary, use_llm=False, settings=settings)
        raw_scores = _mock_judge_scores(pred, summary, factual_check, hal)
        judge_model = "mock-judge-v1"
        is_mock = True
    else:
        user_prompt = build_judge_user_prompt(pred.model_dump(exclude={"mock"}), summary, rubric)
        raw_text, judge_model = call_gemini_json(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            user_content=user_prompt,
            role="judge",
            settings=settings,
            client=client,
            temperature=0.0,
        )
        raw_scores = parse_llm_json(raw_text)
        for key in ("accuracy", "completeness", "no_invented_findings", "clarity", "cautious_wording"):
            if key not in raw_scores:
                raise ValueError(f"Judge response missing required criterion score '{key}'.")
        hal = detect_hallucinations(pred, summary, use_llm=False, settings=settings)
        is_mock = pred.mock

    merged_unsupported: list[str] = []
    for item in list(raw_scores.get("unsupported_claims", [])) + list(hal.get("unsupported_claims", [])):
        cs = str(item).strip()
        if cs and cs not in merged_unsupported:
            merged_unsupported.append(cs)

    total = sum(int(raw_scores[k]) for k in ("accuracy", "completeness", "no_invented_findings", "clarity", "cautious_wording"))
    qg_cfg = rubric.get("quality_gate", {})
    gate_status, gate_reasons = apply_quality_gate(
        total_score=total,
        factual_check=factual_check,
        unsupported_claims=merged_unsupported,
        pass_min=int(qg_cfg.get("pass_min_score", QUALITY_PASS_MIN_SCORE)),
        revise_min=int(qg_cfg.get("revise_min_score", QUALITY_REVISE_MIN_SCORE)),
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return JudgeResult(
        accuracy=int(raw_scores["accuracy"]),
        completeness=int(raw_scores["completeness"]),
        no_invented_findings=int(raw_scores["no_invented_findings"]),
        clarity=int(raw_scores["clarity"]),
        cautious_wording=int(raw_scores["cautious_wording"]),
        unsupported_claims=merged_unsupported,
        evaluation_reason=str(raw_scores.get("evaluation_reason", "No reason provided.")),
        quality_gate_status=gate_status,  # type: ignore[arg-type]
        quality_gate_reasons=gate_reasons,
        manual_review_required=True,
        judge_model_used=judge_model,
        evaluation_time_ms=elapsed_ms,
        mock=is_mock,
    ).model_dump()
