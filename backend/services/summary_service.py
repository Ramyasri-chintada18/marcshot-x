"""Generative AI summary generation & LLM-as-Judge evaluation service.

Dynamically integrates Member 3's ``generative_ai`` modules:
- ``generative_ai/summary_generator.py``
- ``generative_ai/llm_judge.py``
- ``generative_ai/factual_checks.py``

Never transmits raw MRI images to external LLM services.
Never treats LLM judge scores as proof of clinical correctness.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from backend.config import (
    JUDGE_DISCLAIMER,
    SUMMARY_DISCLAIMER,
    Settings,
    get_settings,
    has_gemini_credentials,
)
from backend.database import crud
from backend.database.models import AISummary, AnalysisResult, SummaryEvaluation
from backend.utils.exceptions import ExternalServiceError, ResourceNotFoundError
from backend.utils.response_handler import write_json_artifact
from backend.utils.validators import validate_identifier

logger = logging.getLogger(__name__)

# Patterns suggesting unsupported treatment recommendations or overconfident diagnosis
_TREATMENT_TERMS = (
    "chemotherapy",
    "radiotherapy",
    "radiation therapy",
    "surgery",
    "surgical resection",
    "biopsy is required",
    "prescribe",
    "dosage",
    "medication",
    "start treatment",
    "definitely has",
    "confirmed diagnosis",
    "100% certain",
)

_CAUTIOUS_TERMS = (
    "suggest",
    "potential",
    "preliminary",
    "may indicate",
    "requires",
    "verification",
    "radiologist",
    "research prototype",
    "not a diagnosis",
    "model prediction",
)


class SummaryService:
    """Orchestrates preliminary clinical summary generation and evaluation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._summary_fn = self._try_import(
            "generative_ai.summary_generator",
            ("generate_summary", "create_summary"),
        )
        self._judge_fn = self._try_import(
            "generative_ai.llm_judge",
            ("evaluate_summary", "judge_summary", "score_summary"),
        )
        self._factual_fn = self._try_import(
            "generative_ai.factual_checks",
            ("check_factual_consistency", "run_factual_checks", "validate_summary_facts"),
        )

    @staticmethod
    def _try_import(module_name: str, attr_names: Tuple[str, ...]) -> Optional[Callable]:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            return None
        for attr in attr_names:
            fn = getattr(module, attr, None)
            if callable(fn):
                return fn
        return None

    def _has_groq_credentials(self) -> bool:
        from backend.config import has_groq_credentials as _has_key

        return _has_key(self.settings)

    def _has_groq_sdk(self) -> bool:
        try:
            import groq  # noqa: F401

            return True
        except ImportError:
            return False

    def _effective_groq_model(self) -> str:
        from backend.config import get_effective_generator_model

        return get_effective_generator_model(self.settings)

    def _effective_judge_model(self) -> str:
        from backend.config import get_effective_judge_model

        return get_effective_judge_model(self.settings)

    def get_summary_status(self) -> Dict[str, Any]:
        if self._has_groq_credentials() and self._has_groq_sdk():
            gen_model = self._effective_groq_model()
            jdg_model = self._effective_judge_model()
            if gen_model.lower() == jdg_model.lower():
                return {
                    "available": False,
                    "detail": f"Generator and judge models must differ (both '{gen_model}').",
                }
            return {
                "available": True,
                "detail": f"Groq API ready (generator={gen_model}).",
            }
        if has_gemini_credentials(self.settings) and self.settings.gemini_model:
            return {
                "available": True,
                "detail": f"Google Gen AI SDK ready (model={self.settings.gemini_model}).",
            }
        if self.settings.mock_mode:
            return {
                "available": False,
                "detail": "Groq SDK or GROQ_API_KEY not configured locally; MOCK_MODE=true.",
            }
        return {
            "available": False,
            "detail": "Groq SDK or GROQ_API_KEY not configured.",
        }

    def get_judge_status(self) -> Dict[str, Any]:
        if self._has_groq_credentials() and self._has_groq_sdk():
            gen_model = self._effective_groq_model()
            jdg_model = self._effective_judge_model()
            if gen_model.lower() == jdg_model.lower():
                return {
                    "available": False,
                    "detail": f"Judge and generator models must differ (both '{jdg_model}').",
                }
            return {
                "available": True,
                "detail": f"Groq API judge ready (judge={jdg_model}).",
            }
        if has_gemini_credentials(self.settings) and self.settings.gemini_model:
            return {
                "available": True,
                "detail": f"Google Gen AI SDK judge ready (model={self.settings.gemini_model}).",
            }
        if self.settings.mock_mode:
            return {
                "available": False,
                "detail": "Real LLM judge unavailable; development MOCK_MODE enabled.",
            }
        return {
            "available": False,
            "detail": "GROQ_API_KEY, GEMINI_API_KEY, or generative_ai/llm_judge.py not configured.",
        }

    @staticmethod
    def _build_prediction_payload(analysis: AnalysisResult) -> Dict[str, Any]:
        """Structured non-image payload passed to text-only LLM services."""
        return {
            "analysis_id": analysis.analysis_id,
            "image_id": analysis.image_id,
            "predicted_class": analysis.predicted_class,
            "prediction_score": analysis.prediction_score,
            "tumor_score": analysis.tumor_score,
            "flagged": analysis.flagged,
            "class_scores": analysis.class_scores,
            "model_version": analysis.model_version,
            "disclaimer": SUMMARY_DISCLAIMER,
        }

    def _run_with_timeout(self, fn: Callable[[], Any], stage: str) -> Any:
        """Execute an external LLM call with a non-blocking strict timeout."""
        timeout = self.settings.llm_timeout_seconds
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(fn)
        try:
            return future.result(timeout=timeout)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise ExternalServiceError(
                f"{stage} timed out after {timeout}s.",
                status_code=504,
                error_code="llm_timeout",
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _call_groq_text(self, prompt: str) -> Tuple[str, str]:
        """Call Groq API strictly with structured non-identifying text only."""
        api_key = (self.settings.groq_api_key or os.getenv("GROQ_API_KEY", "")).strip()
        model_name = self._effective_groq_model()
        if not api_key:
            raise ExternalServiceError(
                "GROQ_API_KEY must be configured for Groq LLM calls.",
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

        def _invoke() -> str:
            client = Groq(api_key=api_key, timeout=self.settings.llm_timeout_seconds)
            response = client.chat.completions.create(
                model=model_name,
                temperature=0.1,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a cautious medical research assistant summarizing structured "
                            "4-class brain MRI model outputs. Never invent tumor size, location, "
                            "stage, definitive diagnosis, or treatment recommendations. Always state "
                            "that certified radiologist verification is required."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content
            if not content or not str(content).strip():
                raise ValueError("Empty response received from Groq API.")
            return str(content).strip()

        try:
            text = self._run_with_timeout(_invoke, stage="Groq API call")
            return text, model_name
        except ExternalServiceError:
            raise
        except Exception as exc:
            msg = str(exc)
            lowered = msg.lower()
            if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
                raise ExternalServiceError(
                    "Groq API rate limit or quota exceeded. Please retry later.",
                    status_code=429,
                    error_code="llm_rate_limited",
                ) from exc
            raise ExternalServiceError(
                f"Groq API request failed: {msg}",
                status_code=502,
                error_code="llm_api_error",
            ) from exc

    def _call_gemini_text(self, prompt: str) -> Tuple[str, str]:
        """Call Google Gen AI SDK (``google-genai``) strictly with text only."""
        api_key = self.settings.gemini_api_key
        model_name = self.settings.gemini_model
        if not api_key or not model_name:
            raise ExternalServiceError(
                "GEMINI_API_KEY and GEMINI_MODEL must be configured for external LLM calls.",
                status_code=503,
                error_code="llm_not_configured",
            )

        try:
            from google import genai  # type: ignore
        except ImportError as exc:
            raise ExternalServiceError(
                "Google Gen AI SDK ('google-genai') is not installed.",
                status_code=503,
                error_code="llm_sdk_missing",
            ) from exc

        def _invoke() -> str:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = getattr(response, "text", None)
            if not text or not str(text).strip():
                raise ValueError("Empty response received from Gemini API.")
            return str(text).strip()

        try:
            text = self._run_with_timeout(_invoke, stage="Gemini API call")
            return text, model_name
        except ExternalServiceError:
            raise
        except Exception as exc:
            msg = str(exc)
            lowered = msg.lower()
            if "429" in lowered or "rate limit" in lowered or "quota" in lowered:
                raise ExternalServiceError(
                    "LLM API rate limit or quota exceeded. Please retry later.",
                    status_code=429,
                    error_code="llm_rate_limited",
                ) from exc
            raise ExternalServiceError(
                f"LLM API request failed: {msg}",
                status_code=502,
                error_code="llm_api_error",
            ) from exc

    def _ensure_disclaimer(self, summary_text: str) -> str:
        """Guarantee every stored summary carries a radiologist verification reminder."""
        lowered = summary_text.lower()
        if "radiologist" in lowered and ("verif" in lowered or "review" in lowered):
            return summary_text.strip()
        return f"{summary_text.strip()}\n\nDisclaimer: {SUMMARY_DISCLAIMER}"

    def _generate_mock_summary(self, payload: Dict[str, Any]) -> Tuple[str, str]:
        pred_cls = payload["predicted_class"]
        pred_score = payload["prediction_score"]
        tumor_score = payload["tumor_score"]
        flag_text = (
            "flagged for priority radiologist review"
            if payload["flagged"]
            else "below the abnormality flagging threshold"
        )
        text = (
            f"[MOCK DEV SUMMARY] The automated research model produced a top prediction of "
            f"'{pred_cls}' (score: {pred_score:.2f}) with a combined tumor-class score of "
            f"{tumor_score:.2f}. This image is {flag_text}. This preliminary output describes "
            f"model prediction probabilities only and does not represent a confirmed medical finding "
            f"or treatment recommendation. Mandatory radiologist verification is required."
        )
        return text, "MOCK-SUMMARY-GENERATOR"

    def generate_summary(self, db: Session, analysis_id: str) -> AISummary:
        """Generate and persist a preliminary review summary for an analysis."""
        safe_id = validate_identifier(analysis_id, "analysis_id")
        analysis = crud.get_analysis_result(db, safe_id)
        if not analysis:
            raise ResourceNotFoundError(f"Analysis '{safe_id}' was not found.")

        payload = self._build_prediction_payload(analysis)
        is_mock = bool(analysis.is_mock or self.settings.mock_mode)

        if self.settings.mock_mode:
            summary_text, model_name = self._generate_mock_summary(payload)
            is_mock = True
        elif analysis.is_mock:
            from backend.utils.exceptions import InvalidInputError

            raise InvalidInputError(
                "Cannot generate a real LLM summary for a mock analysis record while MOCK_MODE=false."
            )
        elif self._summary_fn is not None:
            try:
                raw_out = self._run_with_timeout(
                    lambda: self._summary_fn(payload),
                    stage="Summary generator",
                )
                if isinstance(raw_out, dict):
                    summary_text = str(
                        raw_out.get("summary") or raw_out.get("generated_summary") or ""
                    ).strip()
                    model_name = str(
                        raw_out.get("model_name") or self.settings.gemini_model or "member3-summary"
                    )
                else:
                    summary_text = str(raw_out).strip()
                    model_name = self.settings.gemini_model or "member3-summary"
                if not summary_text:
                    raise ExternalServiceError("Summary generator returned an empty summary.")
                is_mock = bool(analysis.is_mock)
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(
                    f"Summary generation module failed: {exc}",
                    status_code=502,
                    error_code="summary_generation_failed",
                ) from exc
        else:
            prompt = (
                "Write a concise, cautious preliminary brain MRI review summary "
                "using ONLY the structured model prediction JSON below. "
                "Rules: Do NOT invent anatomical findings, lesion sizes, locations, or symptoms. "
                "Do NOT provide medical diagnoses or treatment recommendations. "
                "Explicitly state that mandatory radiologist verification is required.\n\n"
                f"Prediction JSON:\n{json.dumps(payload, indent=2)}"
            )
            if self._has_groq_credentials():
                summary_text, model_name = self._call_groq_text(prompt)
            else:
                summary_text, model_name = self._call_gemini_text(prompt)
            is_mock = bool(analysis.is_mock)

        summary_text = self._ensure_disclaimer(summary_text)
        summary_id = f"SUM_{uuid.uuid4().hex[:12].upper()}"

        summary_record = crud.create_ai_summary(
            db,
            summary_id=summary_id,
            analysis_id=analysis.analysis_id,
            generated_summary=summary_text,
            model_name=model_name,
            is_mock=is_mock,
        )
        write_json_artifact(
            self.settings.summaries_dir,
            summary_id,
            {
                "summary_id": summary_record.summary_id,
                "analysis_id": summary_record.analysis_id,
                "image_id": analysis.image_id,
                "generated_summary": summary_record.generated_summary,
                "model_name": summary_record.model_name,
                "disclaimer": SUMMARY_DISCLAIMER,
                "mock": bool(summary_record.is_mock),
                "created_at": summary_record.created_at.isoformat(),
            },
        )
        return summary_record

    def run_deterministic_factual_checks(
        self, summary_text: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run deterministic factual consistency checks alongside Member 3's module."""
        member3_result: Optional[Dict[str, Any]] = None
        if self._factual_fn is not None:
            try:
                res = self._factual_fn(summary=summary_text, prediction=payload)
                if isinstance(res, dict):
                    member3_result = res
            except Exception as exc:
                logger.warning("Member 3 factual_checks failed: %s", exc)

        lowered = summary_text.lower()
        pred_cls = str(payload.get("predicted_class", "")).lower()
        mentions_predicted_class = pred_cls in lowered if pred_cls else False
        mentions_verification = (
            "radiologist" in lowered and ("verif" in lowered or "review" in lowered)
        )
        cautious_hits = [term for term in _CAUTIOUS_TERMS if term in lowered]
        unsupported_terms = [term for term in _TREATMENT_TERMS if term in lowered]

        # Check numeric consistency against all legitimate scores in prediction payload
        numeric_flags: List[str] = []
        valid_floats: List[float] = []
        for key in ("prediction_score", "tumor_score"):
            val = payload.get(key)
            if isinstance(val, (int, float)):
                valid_floats.append(float(val))
        class_scores = payload.get("class_scores")
        if isinstance(class_scores, dict):
            for val in class_scores.values():
                if isinstance(val, (int, float)):
                    valid_floats.append(float(val))

        allowed_tokens = set()
        for val in valid_floats:
            allowed_tokens.update(
                {
                    f"{val:.2f}",
                    f"{val * 100:.0f}%",
                    f"{val * 100:.1f}%",
                    f"{val * 100:.2f}%",
                }
            )

        mentioned_numbers = re.findall(r"\b0\.\d{2}\b|\b\d{1,3}(?:\.\d{1,2})?%", summary_text)
        if valid_floats and mentioned_numbers:
            unexpected = [tok for tok in mentioned_numbers if tok not in allowed_tokens]
            if unexpected:
                numeric_flags.append(
                    f"Summary contains numeric score(s) not matching prediction values: {', '.join(sorted(set(unexpected)))}."
                )

        unsupported_claims = [
            f"Contains disallowed diagnostic/treatment wording: '{t}'"
            for t in unsupported_terms
        ] + numeric_flags

        return {
            "mentions_predicted_class": mentions_predicted_class,
            "mentions_radiologist_verification": mentions_verification,
            "cautious_terms_found": cautious_hits,
            "unsupported_claims": unsupported_claims,
            "member3_checks": member3_result,
            "passed_deterministic_checks": (
                mentions_predicted_class
                and mentions_verification
                and len(unsupported_claims) == 0
            ),
        }

    def _parse_judge_json(self, raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("Judge output must be a JSON object.")
        return data

    @staticmethod
    def _clamp_score(value: Any) -> int:
        try:
            return max(0, min(5, int(round(float(value)))))
        except (TypeError, ValueError):
            return 0

    def evaluate_summary(self, db: Session, summary_id: str) -> SummaryEvaluation:
        """Evaluate a stored AI summary using LLM-as-Judge + deterministic checks."""
        safe_id = validate_identifier(summary_id, "summary_id")
        summary = crud.get_ai_summary(db, safe_id)
        if not summary:
            raise ResourceNotFoundError(f"Summary '{safe_id}' was not found.")

        analysis = crud.get_analysis_result(db, summary.analysis_id)
        if not analysis:
            raise ResourceNotFoundError(
                f"Parent analysis '{summary.analysis_id}' was not found."
            )

        payload = self._build_prediction_payload(analysis)
        factual = self.run_deterministic_factual_checks(
            summary.generated_summary, payload
        )
        unsupported_claims: List[str] = list(factual["unsupported_claims"])
        is_mock = bool(summary.is_mock or self.settings.mock_mode)
        evaluator_name = "deterministic-fallback"

        if self.settings.mock_mode:
            accuracy = 5 if factual["mentions_predicted_class"] else 3
            completeness = (
                4
                if factual["mentions_predicted_class"]
                and factual["mentions_radiologist_verification"]
                else 3
            )
            no_invented = 5 if not unsupported_claims else 2
            clarity = 5 if len(summary.generated_summary.split()) >= 15 else 3
            cautious = 5 if len(factual["cautious_terms_found"]) >= 2 else 3
            evaluator_name = "MOCK-LLM-JUDGE"
            is_mock = True
        elif summary.is_mock:
            from backend.utils.exceptions import InvalidInputError

            raise InvalidInputError(
                "Cannot run real LLM-as-Judge evaluation on a mock summary while MOCK_MODE=false."
            )
        elif self._judge_fn is not None:
            try:
                raw_eval = self._run_with_timeout(
                    lambda: self._judge_fn(
                        summary=summary.generated_summary,
                        prediction=payload,
                    ),
                    stage="LLM judge",
                )
                if not isinstance(raw_eval, dict):
                    raise ValueError("LLM judge module returned non-dict result.")
                accuracy = self._clamp_score(raw_eval.get("accuracy"))
                completeness = self._clamp_score(raw_eval.get("completeness"))
                no_invented = self._clamp_score(raw_eval.get("no_invented_findings"))
                clarity = self._clamp_score(raw_eval.get("clarity"))
                cautious = self._clamp_score(raw_eval.get("cautious_wording"))
                extra_claims = raw_eval.get("unsupported_claims") or []
                for claim in extra_claims:
                    text = str(claim)
                    if text not in unsupported_claims:
                        unsupported_claims.append(text)
                evaluator_name = str(
                    raw_eval.get("evaluator") or self.settings.gemini_model or "member3-llm-judge"
                )
                is_mock = bool(summary.is_mock)
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(
                    f"LLM-as-Judge module failed: {exc}",
                    status_code=502,
                    error_code="llm_judge_failed",
                ) from exc
        else:
            judge_prompt = (
                "Evaluate the preliminary brain MRI AI summary strictly against the "
                "structured prediction JSON. Score each criterion from 0 to 5 integer:\n"
                "- accuracy\n- completeness\n- no_invented_findings\n- clarity\n"
                "- cautious_wording\n"
                "Return ONLY valid JSON with keys: accuracy, completeness, "
                "no_invented_findings, clarity, cautious_wording, unsupported_claims (list of strings).\n\n"
                f"Prediction JSON:\n{json.dumps(payload, indent=2)}\n\n"
                f"Summary:\n{summary.generated_summary}"
            )
            if self._has_groq_credentials():
                raw_text, evaluator_name = self._call_groq_text(judge_prompt)
            else:
                raw_text, evaluator_name = self._call_gemini_text(judge_prompt)
            try:
                parsed = self._parse_judge_json(raw_text)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ExternalServiceError(
                    f"LLM judge returned unparseable JSON: {exc}",
                    status_code=502,
                    error_code="llm_judge_parse_error",
                ) from exc

            accuracy = self._clamp_score(parsed.get("accuracy"))
            completeness = self._clamp_score(parsed.get("completeness"))
            no_invented = self._clamp_score(parsed.get("no_invented_findings"))
            clarity = self._clamp_score(parsed.get("clarity"))
            cautious = self._clamp_score(parsed.get("cautious_wording"))
            for claim in parsed.get("unsupported_claims") or []:
                text = str(claim)
                if text not in unsupported_claims:
                    unsupported_claims.append(text)
            is_mock = bool(summary.is_mock)

        total_score = accuracy + completeness + no_invented + clarity + cautious
        details: Dict[str, Any] = {
            "unsupported_claims": unsupported_claims,
            "manual_review_required": True,
            "factual_checks": factual,
            "evaluator": evaluator_name,
            "max_score": 25,
            "disclaimer": JUDGE_DISCLAIMER,
            "mock": is_mock,
        }

        evaluation_id = f"EVAL_{uuid.uuid4().hex[:12].upper()}"
        return crud.create_summary_evaluation(
            db,
            evaluation_id=evaluation_id,
            summary_id=summary.summary_id,
            accuracy_score=accuracy,
            completeness_score=completeness,
            no_invented_findings_score=no_invented,
            clarity_score=clarity,
            cautious_wording_score=cautious,
            total_score=total_score,
            evaluation_details=details,
            is_mock=is_mock,
        )
