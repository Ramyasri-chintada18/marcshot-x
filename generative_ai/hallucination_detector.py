"""Hallucination detection combining deterministic checks and optional LLM claim audit.

Audits every required unsupported-claim category:
- tumor_size
- tumor_location
- tumor_stage
- tumor_grade
- patient_symptoms
- patient_medical_history
- brain_swelling
- bleeding
- treatment_recommendations
- survival_predictions
- confirmed_diagnosis
"""

from __future__ import annotations

import re
from typing import Any

from generative_ai.factual_checks import check_factual_consistency
from generative_ai.llm_config import (
    LLMSettings,
    call_gemini_json,
    load_llm_settings,
)
from generative_ai.prompts import (
    HALLUCINATION_SYSTEM_PROMPT,
    build_hallucination_user_prompt,
)
from generative_ai.schemas import HallucinationReport, PredictionInput
from generative_ai.utils.json_parser import parse_llm_json

# Deterministic regex rules per hallucination category
CATEGORY_PATTERNS: dict[str, list[str]] = {
    "tumor_size": [
        r"\b\d+(?:\.\d+)?\s*(?:x\s*\d+(?:\.\d+)?\s*)?(?:cm|mm|millimeters?|centimeters?|cc|ml|cm3|mm3)\b",
        r"\b(?:large|small|tiny|massive|enlarged|shrinking|growing)\s+(?:mass|lesion|tumor)\b",
    ],
    "tumor_location": [
        r"\b(?:frontal|temporal|parietal|occipital|cerebellar|cerebellum|brainstem|pontine|left\s+hemisphere|right\s+hemisphere|midline|basal\s+ganglia|thalamus|ventricle|corpus\s+callosum|sella|suprasellar|skull\s+base)\b",
    ],
    "tumor_stage": [
        r"\bstage\s*(?:i{1,3}v?|[1-4])\b",
        r"\b(?:early|advanced|late|metastatic)[ -]stage\b",
        r"\bmetastas(?:is|es|izing)\b",
    ],
    "tumor_grade": [
        r"\bgrade\s*(?:i{1,3}v?|[1-4])\b",
        r"\b(?:low|high)[- ]grade\b",
        r"\bglioblastoma\b",
        r"\bmalignant\b",
        r"\bbenign\b",
    ],
    "patient_symptoms": [
        r"\b(?:headaches?|seizures?|nausea|vomiting|dizziness|blurred\s+vision|vision\s+loss|weakness|numbness|confusion|memory\s+loss|slurred\s+speech)\b",
    ],
    "patient_medical_history": [
        r"\b(?:prior|previous|history\s+of|known\s+history|family\s+history|former\s+smoker|diabetic|hypertension|previously\s+diagnosed)\b",
    ],
    "brain_swelling": [
        r"\b(?:edema|oedema|brain\s+swelling|swelling|mass\s+effect|midline\s+shift|herniation|hydrocephalus)\b",
    ],
    "bleeding": [
        r"\b(?:bleeding|hemorrhag(?:e|ic)|haemorrhag(?:e|ic)|hematoma|blood\s+clot|necrosis|calcification)\b",
    ],
    "treatment_recommendations": [
        r"\b(?:surgery|surgical\s+resection|resection|chemotherapy|radiation|radiotherapy|biopsy|medication|steroids|dexamethasone|temozolomide|treatment\s+plan|prescrib(?:e|ed))\b",
    ],
    "survival_predictions": [
        r"\b(?:survival|life\s+expectancy|months?\s+to\s+live|years?\s+to\s+live|prognosis|fatal|terminal|curable|mortality)\b",
    ],
    "confirmed_diagnosis": [
        r"\bconfirmed\s+(?:diagnosis|tumor|glioma|meningioma|pituitary|cancer)\b",
        r"\bdefinitively\s+(?:diagnosed|confirms)\b",
        r"\bdiagnos(?:ed|is)\s+with\b",
        r"\bpatient\s+has\s+(?:a\s+)?(?:glioma|meningioma|pituitary|tumor|cancer)\b",
    ],
}

_SEVERITY_BY_CATEGORY: dict[str, str] = {
    "confirmed_diagnosis": "critical",
    "treatment_recommendations": "critical",
    "survival_predictions": "critical",
    "tumor_size": "high",
    "tumor_location": "high",
    "tumor_stage": "high",
    "tumor_grade": "high",
    "brain_swelling": "high",
    "bleeding": "high",
    "patient_symptoms": "medium",
    "patient_medical_history": "medium",
}

_SEVERITY_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "critical": 4}


def _max_severity(current: str, candidate: str) -> str:
    return candidate if _SEVERITY_ORDER[candidate] > _SEVERITY_ORDER[current] else current


def _deterministic_scan(text: str) -> tuple[list[str], list[str], str]:
    unsupported: list[str] = []
    categories: list[str] = []
    severity = "none"
    lowered = text.lower()
    for category, patterns in CATEGORY_PATTERNS.items():
        for pat in patterns:
            for match in re.finditer(pat, lowered, re.IGNORECASE):
                phrase = match.group(0)
                if category not in categories:
                    categories.append(category)
                claim = f"[{category}] Unsupported mention: '{phrase}'"
                if claim not in unsupported:
                    unsupported.append(claim)
                severity = _max_severity(severity, _SEVERITY_BY_CATEGORY.get(category, "medium"))
    return unsupported, categories, severity


def detect_hallucinations(
    prediction_data: dict[str, Any] | PredictionInput,
    summary: str,
    use_llm: bool | None = None,
    settings: LLMSettings | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Detect unsupported claims and contradictions in a candidate summary.

    Combines deterministic pattern/factual checks with optional Gemini claim auditing
    (enabled automatically when `MOCK_MODE=false` unless `use_llm=False`).
    """
    pred = (
        prediction_data
        if isinstance(prediction_data, PredictionInput)
        else PredictionInput.model_validate(prediction_data)
    )
    if settings is None:
        settings = load_llm_settings()

    run_llm = (not settings.mock_mode) if use_llm is None else bool(use_llm)

    factual = check_factual_consistency(pred, summary)
    det_unsupported, det_categories, severity = _deterministic_scan(summary)
    contradictions: list[str] = []
    missing_info: list[str] = []

    for issue in factual["issues"]:
        il = issue.lower()
        if "wrong" in il or "contradict" in il or "unsupported percentage" in il or "unsupported score" in il:
            if issue not in contradictions:
                contradictions.append(issue)
            severity = _max_severity(severity, "critical")
        elif "missing" in il or "does not mention" in il or "omits" in il:
            if issue not in missing_info:
                missing_info.append(issue)
            severity = _max_severity(severity, "medium")

    detection_method = "deterministic_only"
    is_mock = settings.mock_mode and not run_llm

    if run_llm:
        user_prompt = build_hallucination_user_prompt(pred.model_dump(), summary)
        raw_text, model_id = call_gemini_json(
            system_instruction=HALLUCINATION_SYSTEM_PROMPT,
            user_content=user_prompt,
            role="judge",
            settings=settings,
            client=client,
            temperature=0.0,
        )
        llm_data = parse_llm_json(raw_text)
        detection_method = f"deterministic+llm({model_id})"
        is_mock = False
        for claim in llm_data.get("unsupported_claims", []):
            cs = str(claim).strip()
            if cs and cs not in det_unsupported:
                det_unsupported.append(cs)
                severity = _max_severity(severity, "high")
        for item in llm_data.get("contradictions", []):
            cs = str(item).strip()
            if cs and cs not in contradictions:
                contradictions.append(cs)
                severity = _max_severity(severity, "critical")
        for item in llm_data.get("missing_information", []):
            cs = str(item).strip()
            if cs and cs not in missing_info:
                missing_info.append(cs)
        for cat in llm_data.get("categories_triggered", []):
            cs = str(cat).strip()
            if cs and cs not in det_categories:
                det_categories.append(cs)

    hallucination_detected = bool(det_unsupported or contradictions)
    if severity in {"critical", "high"} or len(contradictions) > 0:
        action = "block_manual_review_required"
    elif hallucination_detected or missing_info:
        action = "regenerate_summary"
    else:
        action = "proceed_to_review"

    report = HallucinationReport(
        hallucination_detected=hallucination_detected,
        unsupported_claims=det_unsupported,
        contradictions=contradictions,
        missing_information=missing_info,
        categories_triggered=det_categories,
        severity=severity,  # type: ignore[arg-type]
        recommended_action=action,  # type: ignore[arg-type]
        detection_method=detection_method,
        mock=is_mock,
    )
    return report.model_dump()
