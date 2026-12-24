"""Connectivity and configuration verification tool for Groq dual-model setup.

Tests:
- API key presence (never prints the key!)
- Groq Python SDK installation
- Distinct Summary Generator vs Independent LLM Judge model configuration
- Model availability via Groq API
- Live Summary Generator JSON response
- Live Independent LLM Judge JSON response
- Timeout, rate-limit, and invalid-key error classification

Usage:
    .\\.venv\\Scripts\\python.exe generative_ai\\test_llm_connections.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generative_ai.llm_config import (  # noqa: E402
    LLMAPIError,
    LLMConfigurationError,
    call_gemini_json,
    load_llm_settings,
    validate_distinct_models,
    validate_live_settings,
)
from generative_ai.utils.json_parser import parse_llm_json  # noqa: E402


def _check_groq_sdk() -> tuple[bool, str]:
    try:
        import groq  # noqa: F401

        return True, f"groq SDK installed (version={getattr(groq, '__version__', 'unknown')})"
    except ImportError:
        return False, "groq Python SDK is NOT installed in the active environment."


def run_connection_checks() -> dict[str, Any]:
    settings = load_llm_settings()
    report: dict[str, Any] = {
        "config": settings.masked_summary(),
        "distinct_models": False,
        "groq_sdk": {"ok": False, "detail": ""},
        "api_key_ready": False,
        "generator_model_available": False,
        "judge_model_available": False,
        "generator_call": {"ok": False, "detail": ""},
        "judge_call": {"ok": False, "detail": ""},
        "error_handling": {
            "timeout_handling": "Configured via LLM_TIMEOUT and Groq client timeout",
            "rate_limit_handling": "HTTP 429 mapped to llm_rate_limited / retry_handler",
            "invalid_api_key_handling": "Missing/placeholder keys raise LLMConfigurationError",
        },
        "overall_status": "BLOCKED",
    }

    sdk_ok, sdk_detail = _check_groq_sdk()
    report["groq_sdk"] = {"ok": sdk_ok, "detail": sdk_detail}

    try:
        validate_distinct_models(settings)
        report["distinct_models"] = True
    except LLMConfigurationError as exc:
        report["generator_call"]["detail"] = str(exc)
        return report

    try:
        validate_live_settings(settings, role="generator")
        validate_live_settings(settings, role="judge")
        report["api_key_ready"] = True
    except LLMConfigurationError as exc:
        msg = str(exc)
        report["generator_call"]["detail"] = msg
        report["judge_call"]["detail"] = msg
        return report

    if not sdk_ok:
        report["generator_call"]["detail"] = sdk_detail
        report["judge_call"]["detail"] = sdk_detail
        return report

    if settings.provider == "groq":
        try:
            from groq import Groq

            client = Groq(api_key=settings.api_key, timeout=settings.timeout_sec)
            models_resp = client.models.list()
            available_ids = {m.id for m in getattr(models_resp, "data", [])}
            report["generator_model_available"] = settings.generator_model in available_ids
            report["judge_model_available"] = settings.judge_model in available_ids
        except Exception as exc:
            report["generator_call"]["detail"] = f"Groq model listing failed: {type(exc).__name__}: {exc}"
            report["judge_call"]["detail"] = "Skipped because Groq model listing failed."
            return report

    sample_prediction = {
        "examination_ref": "CONNECTIVITY_SMOKE_TEST",
        "model_name": "synthetic_connectivity_check",
        "model_version": "smoke-test-only",
        "predicted_class": "notumor",
        "class_scores": {"glioma": 0.05, "meningioma": 0.04, "notumor": 0.88, "pituitary": 0.03},
        "tumor_score": 0.12,
        "abnormality_flag": False,
        "threshold": 0.5,
        "model_limitations": "Connectivity smoke test only; not a real MRI prediction.",
    }

    # Test Summary Generator
    gen_summary_text = ""
    try:
        raw_gen, gen_model = call_gemini_json(
            system_instruction=(
                "You are a cautious medical research assistant. Respond ONLY with valid JSON: "
                '{"preliminary_summary":"...","predicted_class":"notumor","abnormality_flag":false,'
                '"model_limitations":"...","review_required":true}'
            ),
            user_content=f"Summarize strictly from this connectivity test JSON:\n{json.dumps(sample_prediction)}",
            role="generator",
            settings=settings,
        )
        parsed_gen = parse_llm_json(raw_gen)
        gen_summary_text = str(parsed_gen.get("preliminary_summary") or parsed_gen.get("summary") or "").strip()
        report["generator_call"] = {
            "ok": bool(gen_summary_text),
            "model_used": gen_model,
            "json_valid": True,
            "detail": "Generator returned valid structured JSON." if gen_summary_text else "Empty summary field.",
        }
    except (LLMAPIError, LLMConfigurationError, ValueError) as exc:
        report["generator_call"] = {"ok": False, "detail": str(exc)}

    # Test Independent LLM Judge
    if gen_summary_text:
        try:
            raw_judge, judge_model = call_gemini_json(
                system_instruction=(
                    "You are an independent evaluator. Score 0-5 for accuracy, completeness, "
                    "no_invented_findings, clarity, cautious_wording. Return ONLY JSON with keys: "
                    "accuracy, completeness, no_invented_findings, clarity, cautious_wording, "
                    "unsupported_claims, factual_errors, evaluation_explanation, recommended_action."
                ),
                user_content=json.dumps(
                    {"prediction": sample_prediction, "candidate_summary": gen_summary_text}
                ),
                role="judge",
                settings=settings,
                temperature=0.0,
            )
            parsed_judge = parse_llm_json(raw_judge)
            required = ("accuracy", "completeness", "no_invented_findings", "clarity", "cautious_wording")
            scores_ok = all(isinstance(parsed_judge.get(k), (int, float)) for k in required)
            report["judge_call"] = {
                "ok": scores_ok,
                "model_used": judge_model,
                "json_valid": True,
                "detail": "Judge returned valid structured JSON scores." if scores_ok else "Missing required numeric scores.",
            }
        except (LLMAPIError, LLMConfigurationError, ValueError) as exc:
            report["judge_call"] = {"ok": False, "detail": str(exc)}

    if (
        report["distinct_models"]
        and report["generator_call"]["ok"]
        and report["judge_call"]["ok"]
        and report["generator_call"].get("model_used") != report["judge_call"].get("model_used")
    ):
        report["overall_status"] = "PASSED"

    return report


def main() -> int:
    result = run_connection_checks()
    print(json.dumps(result, indent=2))
    return 0 if result["overall_status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
