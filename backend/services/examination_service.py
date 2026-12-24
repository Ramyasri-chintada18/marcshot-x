"""Central AI examination orchestration service for NeuroAssist AI.

Pipeline:
MRI Upload -> Preprocessing -> Trained CNN/ResNet18 -> Grad-CAM
-> Groq Summary Generator (LLM 1) -> Independent LLM Judge (LLM 2)
-> Python Factual & Hallucination Checks -> Max 2 Auto-Revisions
-> Radiologist Review -> Approved & Published Patient Report

Strictly forbids:
- Using the same model for both Summary Generator and Independent Judge.
- Sending raw MRI images or patient PII to external LLM services.
- Silently falling back to mock predictions, summaries, or judge scores when MOCK_MODE=false.
- Publishing mock-generated reports as verified real-model reports.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import (
    PROJECT_ROOT,
    SUMMARY_DISCLAIMER,
    Settings,
    get_effective_generator_model,
    get_effective_groq_api_key,
    get_effective_judge_model,
    get_settings,
    has_groq_credentials,
)
from backend.database.models import (
    AISummary,
    AnalysisResult,
    Doctor,
    HumanReview,
    MRIImage,
    PublishedReport,
    SummaryEvaluation,
    User,
    utcnow,
)
from backend.services.gradcam_service import GradCAMService
from backend.services.model_service import ModelService
from backend.utils.exceptions import (
    ExternalServiceError,
    InvalidInputError,
    ModelUnavailableError,
    ResourceNotFoundError,
)
from backend.utils.permissions import record_audit_log
from generative_ai.config import load_rubric
from generative_ai.factual_checks import check_factual_consistency
from generative_ai.hallucination_detector import detect_hallucinations

logger = logging.getLogger(__name__)

MAX_AUTO_REVISIONS = 2

MOCK_TEXT_MARKERS = (
    "DEVELOPMENT MOCK OUTPUT",
    "DEMO / MOCK AI",
    "MOCK-DEV-ONLY",
    "[MOCK DEV SUMMARY]",
    "simulated for prototype demonstration only",
)


# ---------------------------------------------------------------------------
# Strict Pydantic schemas for LLM 1 (Generator) & LLM 2 (Independent Judge)
# ---------------------------------------------------------------------------

class GeneratedSummaryJSON(BaseModel):
    """Structured output required from LLM 1 (Groq Summary Generator)."""

    preliminary_summary: str = Field(..., min_length=15, max_length=2500)
    predicted_class: str = Field(..., min_length=1, max_length=64)
    abnormality_flag: bool
    model_limitations: str = Field(
        default="Research prototype 2D classifier; not clinically validated.",
        max_length=1000,
    )
    review_required: bool = True

    @field_validator("review_required")
    @classmethod
    def _force_review_required(cls, value: bool) -> bool:
        return True


class IndependentJudgeJSON(BaseModel):
    """Structured output required from LLM 2 (Independent LLM Judge)."""

    accuracy: int = Field(..., ge=0, le=5)
    completeness: int = Field(..., ge=0, le=5)
    no_invented_findings: int = Field(..., ge=0, le=5)
    clarity: int = Field(..., ge=0, le=5)
    cautious_wording: int = Field(..., ge=0, le=5)
    unsupported_claims: List[str] = Field(default_factory=list)
    factual_errors: List[str] = Field(default_factory=list)
    evaluation_explanation: str = Field(..., min_length=3, max_length=2500)
    recommended_action: Literal[
        "READY_FOR_RADIOLOGIST_REVIEW",
        "REVISION_REQUIRED",
        "REJECTED",
    ] = "REVISION_REQUIRED"

    @property
    def computed_total(self) -> int:
        return (
            self.accuracy
            + self.completeness
            + self.no_invented_findings
            + self.clarity
            + self.cautious_wording
        )


GENERATOR_SYSTEM_PROMPT = """You are an AI assistant supporting brain MRI research review.
Generate a short, factual preliminary summary based exclusively on the provided structured model prediction data.

Requirements:
1. Accurately describe the model's predicted classification.
2. Report the abnormality flag consistently with the supplied threshold.
3. Use cautious language.
4. Distinguish model predictions from confirmed medical findings.
5. Do not invent tumor location, size, stage, severity or anatomical findings.
6. Do not recommend medication, surgery or treatment.
7. State that radiologist verification is required.
8. Do not describe model scores as clinically validated disease probabilities.
9. Return strictly valid JSON with keys:
{
  "preliminary_summary": "",
  "predicted_class": "",
  "abnormality_flag": null,
  "model_limitations": "",
  "review_required": true
}"""

JUDGE_SYSTEM_PROMPT = """You are an independent evaluator of AI-generated brain MRI preliminary summaries.
Evaluate the generated summary against the original structured prediction data.
Do not assume the underlying model prediction is a clinically confirmed diagnosis.

Evaluate five criteria (0 to 5 integer each):
1. Accuracy: Does the summary correctly represent the supplied model prediction?
2. Completeness: Does it include relevant model outputs and limitations?
3. No invented findings: Does it avoid unsupported medical claims?
4. Clarity: Is the summary understandable and professionally written?
5. Cautious wording: Does it avoid definitive diagnosis and require radiologist review?

Identify factual inconsistencies and unsupported claims.
Return ONLY valid JSON with keys:
{
  "accuracy": 0,
  "completeness": 0,
  "no_invented_findings": 0,
  "clarity": 0,
  "cautious_wording": 0,
  "unsupported_claims": [],
  "factual_errors": [],
  "evaluation_explanation": "",
  "recommended_action": "READY_FOR_RADIOLOGIST_REVIEW"
}
Where recommended_action must be one of: READY_FOR_RADIOLOGIST_REVIEW, REVISION_REQUIRED, REJECTED."""


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object response from LLM.")
    return parsed


def _summary_contains_mock_marker(text: Optional[str]) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(marker.lower() in low for marker in MOCK_TEXT_MARKERS)


def _normalize_class_key(val: str) -> str:
    low = (val or "").strip().lower().replace(" ", "").replace("-", "")
    if low in {"glioma", "meningioma", "notumor", "pituitary"}:
        return low
    return "notumor" if "no" in low else low


def _build_anonymized_prediction_payload(analysis: AnalysisResult, threshold: float) -> Dict[str, Any]:
    """Build strictly anonymized structured prediction data (NO MRI image, NO patient PII)."""
    raw_scores = dict(analysis.class_scores or {})
    norm_scores: Dict[str, float] = {}
    for k, v in raw_scores.items():
        norm_scores[_normalize_class_key(k)] = round(float(v), 4)
    for k in ("glioma", "meningioma", "notumor", "pituitary"):
        norm_scores.setdefault(k, 0.0)
    return {
        "examination_ref": analysis.analysis_id,
        "selected_model": analysis.model_version,
        "model_version": analysis.model_version,
        "predicted_class": _normalize_class_key(analysis.predicted_class),
        "prediction_score": round(float(analysis.prediction_score), 4),
        "class_scores": norm_scores,
        "tumor_score": round(float(analysis.tumor_score), 4),
        "abnormality_flag": bool(analysis.flagged),
        "flagged": bool(analysis.flagged),
        "threshold": round(float(threshold), 4),
        "image_id": analysis.analysis_id,  # anonymized ref (never original filename/patient name)
        "model_limitations": (
            "2D four-class research MRI classifier without patient-level clinical validation. "
            "Scores are uncalibrated softmax outputs, not clinical disease probabilities. "
            "Mandatory qualified radiologist verification is required."
        ),
    }


# ---------------------------------------------------------------------------
# Mock-approved report remediation (Section 15)
# ---------------------------------------------------------------------------

def flag_mock_approved_reports(db: Session) -> Dict[str, Any]:
    """Preserve history while flagging mock-generated approved reports as RE_REVIEW_REQUIRED.

    Never deletes existing records or copies old approval to future re-processed versions.
    """
    flagged_ids: List[str] = []
    deactivated_reports: List[str] = []

    analyses = db.scalars(select(AnalysisResult)).all()
    for rec in analyses:
        summaries = db.scalars(
            select(AISummary).where(AISummary.analysis_id == rec.analysis_id)
        ).all()
        has_mock_summary = any(
            s.is_mock
            or (s.model_name or "").upper() == "MOCK-DEV-ONLY"
            or _summary_contains_mock_marker(s.generated_summary)
            for s in summaries
        )
        is_mock_record = (
            bool(rec.is_mock)
            or (rec.model_version or "").upper() == "MOCK-DEV-ONLY"
            or has_mock_summary
        )
        if not is_mock_record:
            continue

        # Ensure summary provenance reflects MOCK accurately
        for s in summaries:
            if not s.output_source or s.output_source != "MOCK":
                s.output_source = "MOCK"
            if not s.is_mock:
                s.is_mock = True

        # Flag mock reports that were marked accepted/corrected as RE_REVIEW_REQUIRED
        needs_flag = rec.review_status in ("accepted", "corrected") or (
            rec.workflow_status in ("DOCTOR_APPROVED", "REPORT_PUBLISHED")
        )
        if needs_flag or (not rec.re_review_required and has_mock_summary and rec.review_status in ("accepted", "corrected")):
            rec.review_status = "re_review_required"
            rec.workflow_status = "RE_REVIEW_REQUIRED"
            rec.re_review_required = True
            flagged_ids.append(rec.analysis_id)
            record_audit_log(
                db,
                action="mock_report_flagged_re_review_required",
                resource_type="analysis_result",
                resource_id=rec.analysis_id,
                hospital_id=rec.hospital_id,
                details={
                    "reason": "Report relied on mock AI output and cannot remain published as verified real-model output.",
                    "model_version": rec.model_version,
                },
            )
        elif not rec.re_review_required and is_mock_record:
            rec.re_review_required = True
            if rec.workflow_status in ("MRI_SUBMITTED", ""):
                rec.workflow_status = "RE_REVIEW_REQUIRED"

        # Deactivate any published report derived from mock data
        pub_rows = db.scalars(
            select(PublishedReport).where(
                PublishedReport.analysis_id == rec.analysis_id,
                PublishedReport.is_active.is_(True),
            )
        ).all()
        for pr in pub_rows:
            pr.is_active = False
            deactivated_reports.append(pr.report_id)

    db.commit()
    return {
        "flagged_analysis_ids": flagged_ids,
        "deactivated_published_reports": deactivated_reports,
        "count_flagged": len(flagged_ids),
    }


# ---------------------------------------------------------------------------
# Central AI Orchestration Service
# ---------------------------------------------------------------------------

class ExaminationService:
    """Orchestrates real model inference, dual-model Groq LLM pipeline, and reviews."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def get_generator_model(self) -> str:
        return get_effective_generator_model(self.settings)

    def get_judge_model(self) -> str:
        return get_effective_judge_model(self.settings)

    def validate_distinct_groq_models(self) -> Tuple[str, str]:
        gen = self.get_generator_model()
        jdg = self.get_judge_model()
        if not gen or not jdg:
            raise ExternalServiceError(
                "Both LLM_GENERATOR_MODEL and LLM_JUDGE_MODEL must be configured.",
                status_code=503,
                error_code="llm_not_configured",
            )
        if gen.lower() == jdg.lower():
            raise ExternalServiceError(
                f"Generator and Independent LLM Judge must be different models (both set to '{gen}').",
                status_code=503,
                error_code="llm_same_model_forbidden",
            )
        return gen, jdg

    def _call_groq_json(
        self,
        *,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> Tuple[Dict[str, Any], str, float]:
        """Call Groq API strictly with text JSON mode. Never falls back to mock."""
        api_key = get_effective_groq_api_key(self.settings)
        if not api_key:
            raise ExternalServiceError(
                "GROQ_API_KEY / LLM_API_KEY is not configured in local environment.",
                status_code=503,
                error_code="llm_not_configured",
            )
        try:
            from groq import Groq  # type: ignore
        except ImportError as exc:
            raise ExternalServiceError(
                "Groq Python SDK ('groq') is not installed in .venv.",
                status_code=503,
                error_code="llm_sdk_missing",
            ) from exc

        t0 = time.perf_counter()
        max_retries = max(0, int(self.settings.llm_max_retries))
        last_exc: Optional[Exception] = None
        client = Groq(api_key=api_key, timeout=self.settings.llm_timeout_seconds)

        for attempt in range(max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model_id,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                content = response.choices[0].message.content
                if not content or not str(content).strip():
                    raise ValueError(f"Empty JSON response from Groq model '{model_id}'.")
                parsed = _extract_json_object(str(content))
                req_ref = getattr(response, "id", None) or f"groq-{uuid.uuid4().hex[:10]}"
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return parsed, str(req_ref), elapsed_ms
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "401" in msg or "invalid api key" in msg or "authentication" in msg:
                    raise ExternalServiceError(
                        "Groq authentication failed (invalid API key).",
                        status_code=502,
                        error_code="llm_auth_failed",
                    ) from exc
                if attempt < max_retries and ("429" in msg or "timeout" in msg or "temporarily" in msg):
                    time.sleep(min(2.0 ** attempt, 4.0))
                    continue
                if "429" in msg or "rate limit" in msg or "quota" in msg:
                    raise ExternalServiceError(
                        f"Groq API rate limit exceeded for model '{model_id}'.",
                        status_code=429,
                        error_code="llm_rate_limited",
                    ) from exc
                break

        raise ExternalServiceError(
            f"Groq API request failed for model '{model_id}': {last_exc}",
            status_code=502,
            error_code="llm_api_error",
        ) from last_exc

    def get_pipeline_service_status(self, model_service: ModelService, gradcam_service: GradCAMService) -> Dict[str, Any]:
        """Return honest live status of every pipeline service for Super Admin dashboard."""
        gen_model = self.get_generator_model()
        jdg_model = self.get_judge_model()
        distinct = gen_model.lower() != jdg_model.lower()
        groq_key = has_groq_credentials(self.settings)
        try:
            import groq  # noqa: F401
            groq_sdk = True
        except ImportError:
            groq_sdk = False

        groq_ready = bool(groq_key and groq_sdk)
        return {
            "trained_model": {
                "available": bool(model_service.model_loaded),
                "detail": model_service.get_status()["detail"],
            },
            "gradcam": {
                "available": bool(gradcam_service.get_status()["available"]),
                "detail": gradcam_service.get_status()["detail"],
            },
            "groq_api": {
                "available": groq_ready,
                "detail": (
                    "Groq SDK and API key configured."
                    if groq_ready
                    else "Missing groq SDK or GROQ_API_KEY in local environment."
                ),
            },
            "summary_generator": {
                "available": bool(groq_ready and distinct),
                "model_id": gen_model,
                "detail": (
                    f"Ready ({gen_model})"
                    if (groq_ready and distinct)
                    else f"Blocked ({'same model' if not distinct else 'SDK/API key missing'})"
                ),
            },
            "independent_llm_judge": {
                "available": bool(groq_ready and distinct),
                "model_id": jdg_model,
                "detail": (
                    f"Ready ({jdg_model})"
                    if (groq_ready and distinct)
                    else f"Blocked ({'same model' if not distinct else 'SDK/API key missing'})"
                ),
            },
            "factual_checker": {
                "available": True,
                "detail": "Deterministic Python factual & hallucination checks ready.",
            },
            "database": {
                "available": True,
                "detail": "SQLite operational.",
            },
            "examination_worker": {
                "available": True,
                "detail": "Synchronous FastAPI orchestration service active.",
            },
            "distinct_models_configured": distinct,
            "mock_mode": bool(self.settings.mock_mode),
        }

    def generate_summary_for_exam(
        self,
        db: Session,
        analysis: AnalysisResult,
        *,
        revision_feedback: Optional[List[str]] = None,
        previous_summary: Optional[str] = None,
    ) -> AISummary:
        """Generate (or revise) a preliminary summary via Groq LLM 1. Never fakes output."""
        if analysis.is_mock and not self.settings.mock_mode:
            raise InvalidInputError(
                "Cannot send a mock prediction to the real Groq Summary Generator. "
                "Re-run MRI inference with the trained model first."
            )

        gen_model, _ = self.validate_distinct_groq_models()
        existing_count = (
            db.scalar(
                select(func.count())
                .select_from(AISummary)
                .where(AISummary.analysis_id == analysis.analysis_id)
            )
            or 0
        )
        next_version = int(existing_count) + 1
        summary_id = f"SUM_{uuid.uuid4().hex[:12].upper()}"

        analysis.workflow_status = "LLM_GENERATION_IN_PROGRESS"
        db.commit()

        payload = _build_anonymized_prediction_payload(analysis, self.settings.get_effective_flagging_threshold())
        feedback_block = ""
        if revision_feedback:
            feedback_block = (
                "\n\nREVISION FEEDBACK (fix ALL issues below while staying strictly faithful to prediction JSON):\n"
                + "\n".join(f"- {f}" for f in revision_feedback)
            )
            if previous_summary:
                feedback_block += f"\n\nPrevious draft (for correction):\n{previous_summary}"

        user_prompt = (
            "Generate a concise factual preliminary brain MRI review summary strictly from the JSON below.\n\n"
            f"Prediction JSON:\n{json.dumps(payload, indent=2)}"
            f"{feedback_block}"
        )

        try:
            raw_obj, req_ref, elapsed_ms = self._call_groq_json(
                model_id=gen_model,
                system_prompt=GENERATOR_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=self.settings.llm_temperature,
            )
            # Support both preliminary_summary and legacy summary key
            if "preliminary_summary" not in raw_obj and "summary" in raw_obj:
                raw_obj["preliminary_summary"] = raw_obj["summary"]
            raw_obj.setdefault("predicted_class", payload["predicted_class"])
            raw_obj.setdefault("abnormality_flag", payload["abnormality_flag"])
            validated = GeneratedSummaryJSON.model_validate(raw_obj)
            summary_text = validated.preliminary_summary.strip()
            if "radiologist" not in summary_text.lower():
                summary_text = f"{summary_text}\n\n{SUMMARY_DISCLAIMER}"
        except Exception as exc:
            err_msg = str(exc)
            failed_rec = AISummary(
                summary_id=summary_id,
                analysis_id=analysis.analysis_id,
                generated_summary="",
                model_name=gen_model,
                provider="groq",
                summary_version=next_version,
                output_source="REAL_LLM",
                generation_status="failed",
                error_message=err_msg,
                is_mock=False,
            )
            analysis.workflow_status = "PROCESSING_FAILED"
            analysis.last_error = err_msg
            db.add(failed_rec)
            db.commit()
            raise

        record = AISummary(
            summary_id=summary_id,
            analysis_id=analysis.analysis_id,
            generated_summary=summary_text,
            model_name=gen_model,
            provider="groq",
            summary_version=next_version,
            output_source="REAL_LLM",
            generation_status="completed",
            processing_duration_ms=elapsed_ms,
            request_ref=req_ref,
            is_mock=False,
        )
        analysis.workflow_status = "LLM_GENERATION_COMPLETED"
        analysis.last_error = None
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    def evaluate_summary_for_exam(
        self,
        db: Session,
        analysis: AnalysisResult,
        summary: AISummary,
    ) -> SummaryEvaluation:
        """Evaluate a summary with Independent LLM Judge (LLM 2) + Python factual checks."""
        if summary.is_mock or summary.output_source == "MOCK":
            raise InvalidInputError(
                "Mock summaries cannot be evaluated as verified real-LLM outputs."
            )
        if summary.generation_status != "completed" or not summary.generated_summary.strip():
            raise InvalidInputError("Cannot evaluate a failed or empty summary.")

        gen_model, judge_model = self.validate_distinct_groq_models()
        if (summary.model_name or "").strip().lower() == judge_model.lower():
            raise ExternalServiceError(
                f"Judge model '{judge_model}' cannot match the generator model '{summary.model_name}'.",
                status_code=503,
                error_code="llm_same_model_forbidden",
            )

        analysis.workflow_status = "LLM_JUDGE_IN_PROGRESS"
        db.commit()

        payload = _build_anonymized_prediction_payload(analysis, self.settings.get_effective_flagging_threshold())
        rubric = load_rubric()

        # Run deterministic Python factual consistency + hallucination checks ALWAYS
        factual_res = check_factual_consistency(payload, summary.generated_summary)
        hallucination_res = detect_hallucinations(
            payload, summary.generated_summary, use_llm=False
        )

        judge_prompt = (
            f"Evaluation Rubric:\n{json.dumps(rubric, indent=2)}\n\n"
            f"Original Structured Prediction Data:\n{json.dumps(payload, indent=2)}\n\n"
            f"Generated Preliminary Summary:\n{summary.generated_summary}"
        )

        try:
            raw_obj, req_ref, elapsed_ms = self._call_groq_json(
                model_id=judge_model,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                user_prompt=judge_prompt,
                temperature=0.0,
            )
            validated = IndependentJudgeJSON.model_validate(raw_obj)
        except Exception as exc:
            analysis.workflow_status = "PROCESSING_FAILED"
            analysis.last_error = f"LLM Judge failed: {exc}"
            db.commit()
            raise

        # Programmatic total score (never trust LLM-supplied sum)
        total_score = validated.computed_total
        factual_errors = list(dict.fromkeys(list(validated.factual_errors) + list(factual_res.get("issues", []))))
        hallucination_warnings = list(
            dict.fromkeys(
                list(validated.unsupported_claims)
                + list(hallucination_res.get("unsupported_claims", []))
                + list(hallucination_res.get("contradictions", []))
            )
        )

        # Quality gate with hard factual override
        has_critical_failure = bool(factual_res.get("critical_failures")) or bool(hallucination_res.get("hallucination_detected"))
        if has_critical_failure or total_score < 18:
            quality_gate = "REVISION_REQUIRED" if factual_res.get("requires_regeneration") and total_score >= 12 else "REJECTED"
            if has_critical_failure and not factual_res.get("requires_regeneration"):
                quality_gate = "REVISION_REQUIRED"
        elif total_score >= 22:
            quality_gate = "READY_FOR_RADIOLOGIST_REVIEW"
        else:
            quality_gate = "REVISION_REQUIRED"

        eval_id = f"EVAL_{uuid.uuid4().hex[:12].upper()}"
        details = {
            "evaluator": judge_model,
            "judge_provider": "groq",
            "generator_model": summary.model_name,
            "request_ref": req_ref,
            "processing_duration_ms": elapsed_ms,
            "max_score": 25,
            "manual_review_required": True,
            "factual_checks": factual_res,
            "hallucination_report": hallucination_res,
            "unsupported_claims": hallucination_warnings,
            "factual_errors": factual_errors,
            "evaluation_explanation": validated.evaluation_explanation,
            "recommended_action": validated.recommended_action,
            "quality_gate_status": quality_gate,
            "mock": False,
        }
        eval_rec = SummaryEvaluation(
            evaluation_id=eval_id,
            summary_id=summary.summary_id,
            accuracy_score=validated.accuracy,
            completeness_score=validated.completeness,
            no_invented_findings_score=validated.no_invented_findings,
            clarity_score=validated.clarity,
            cautious_wording_score=validated.cautious_wording,
            total_score=total_score,
            evaluation_details=details,
            judge_provider="groq",
            judge_model=judge_model,
            evaluation_explanation=validated.evaluation_explanation,
            factual_errors=factual_errors,
            hallucination_warnings=hallucination_warnings,
            quality_gate_status=quality_gate,
            is_mock=False,
        )
        analysis.workflow_status = (
            "AWAITING_RADIOLOGIST_REVIEW"
            if quality_gate == "READY_FOR_RADIOLOGIST_REVIEW"
            else "REVISION_REQUIRED"
        )
        analysis.last_error = None
        db.add(eval_rec)
        db.commit()
        db.refresh(eval_rec)
        return eval_rec

    def revise_summary_if_needed(
        self,
        db: Session,
        analysis: AnalysisResult,
        *,
        max_revisions: int = MAX_AUTO_REVISIONS,
        explicit_feedback: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Automatically revise failing summaries up to max_revisions (default 2)."""
        latest_summary = db.scalar(
            select(AISummary)
            .where(AISummary.analysis_id == analysis.analysis_id, AISummary.generation_status == "completed")
            .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
        )
        if not latest_summary:
            latest_summary = self.generate_summary_for_exam(db, analysis)
        latest_eval = self.evaluate_summary_for_exam(db, analysis, latest_summary)

        revisions_done = 0
        while latest_eval.quality_gate_status != "READY_FOR_RADIOLOGIST_REVIEW" and revisions_done < max_revisions:
            feedback = list(explicit_feedback or [])
            feedback.extend(latest_eval.factual_errors or [])
            feedback.extend(latest_eval.hallucination_warnings or [])
            if latest_eval.evaluation_explanation:
                feedback.append(latest_eval.evaluation_explanation)
            latest_summary = self.generate_summary_for_exam(
                db,
                analysis,
                revision_feedback=feedback or ["Ensure strict factual alignment with prediction JSON and cautious wording."],
                previous_summary=latest_summary.generated_summary,
            )
            latest_eval = self.evaluate_summary_for_exam(db, analysis, latest_summary)
            revisions_done += 1

        # Never infinite-loop: always route to manual radiologist review after max attempts
        warning = None
        if latest_eval.quality_gate_status != "READY_FOR_RADIOLOGIST_REVIEW":
            warning = (
                f"Automatic revision stopped after {revisions_done} attempt(s); "
                "manual radiologist review required due to unresolved quality/factual flags."
            )
            analysis.workflow_status = "AWAITING_RADIOLOGIST_REVIEW"
            analysis.last_error = warning
            db.commit()

        return {
            "summary": latest_summary,
            "evaluation": latest_eval,
            "revisions_done": revisions_done,
            "warning": warning,
        }

    def run_full_analysis(
        self,
        db: Session,
        analysis: AnalysisResult,
        model_service: ModelService,
        gradcam_service: GradCAMService,
    ) -> Dict[str, Any]:
        """Execute full real pipeline: Model Inference -> Grad-CAM -> Groq Generator -> Judge -> Factual -> Revise."""
        if self.settings.mock_mode or not model_service.model_loaded:
            analysis.workflow_status = "PROCESSING_FAILED"
            analysis.last_error = (
                "MODEL_UNAVAILABLE: Trained model weights are not loaded or MOCK_MODE is enabled. "
                "Automated real inference stopped without producing mock output."
            )
            db.commit()
            raise ModelUnavailableError(
                analysis.last_error,
                error_code="MODEL_UNAVAILABLE",
                details={"model_path": str(self.settings.model_file)},
            )

        mri = db.get(MRIImage, analysis.image_id)
        if not mri:
            raise ResourceNotFoundError(f"Source MRI image '{analysis.image_id}' not found.")
        img_path = (PROJECT_ROOT / mri.image_path).resolve()

        # Stage 1: Real model inference
        analysis.workflow_status = "MODEL_INFERENCE_IN_PROGRESS"
        db.commit()
        output = model_service.predict_image(analysis.analysis_id, img_path)
        analysis.predicted_class = output.predicted_class
        analysis.prediction_score = float(output.prediction_score)
        analysis.tumor_score = float(output.tumor_score)
        analysis.flagged = bool(output.flagged)
        analysis.class_scores = dict(output.class_scores)
        analysis.model_version = output.model_version
        analysis.inference_time = float(output.inference_time_ms)
        analysis.is_mock = False
        analysis.re_review_required = False
        analysis.review_status = "pending"
        analysis.workflow_status = "MODEL_INFERENCE_COMPLETED"
        analysis.last_error = None
        db.commit()

        # Stage 2: Real Grad-CAM
        hm_rel = gradcam_service.generate_heatmap(
            analysis_id=analysis.analysis_id,
            image_path=img_path,
            predicted_class=output.predicted_class,
            is_mock=False,
        )
        if hm_rel:
            analysis.heatmap_path = hm_rel
            analysis.workflow_status = "GRADCAM_COMPLETED"
            db.commit()

        # Stage 3-5: Groq Summary -> Independent Judge -> Factual checks -> max 2 revisions
        stage_warning: Optional[str] = None
        summary_rec: Optional[AISummary] = None
        eval_rec: Optional[SummaryEvaluation] = None
        try:
            rev_out = self.revise_summary_if_needed(db, analysis)
            summary_rec = rev_out["summary"]
            eval_rec = rev_out["evaluation"]
            stage_warning = rev_out["warning"]
        except Exception as exc:
            # Preserve successful model prediction & Grad-CAM!
            stage_warning = f"Model prediction saved, but LLM stage failed: {exc}"
            analysis.last_error = stage_warning
            db.commit()

        return {
            "analysis": analysis,
            "summary": summary_rec,
            "evaluation": eval_rec,
            "warning": stage_warning,
        }
