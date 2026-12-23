"""Deterministic factual consistency checks comparing a summary against prediction data."""

from __future__ import annotations

import re
from typing import Any

from generative_ai.schemas import FactualCheckResult, PredictionInput

_MEASUREMENT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:x\s*\d+(?:\.\d+)?\s*)?(?:cm|mm|millimeters?|centimeters?|inches?|in\.|cc|ml|mL|cm3|mm3)\b",
    re.IGNORECASE,
)
_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_DECIMAL_SCORE_RE = re.compile(r"\b(0\.\d{1,4}|1\.0{1,4})\b")
_IMAGE_ID_RE = re.compile(r"\b(MRI[_-]?\d+|IMG[_-]?\d+|gl_\d+|me_\d+|no_\d+|pi_\d+)\b", re.IGNORECASE)

_CONFIRMED_DIAGNOSIS_PATTERNS = [
    r"\bconfirmed\s+(?:diagnosis|tumor|glioma|meningioma|pituitary|cancer)\b",
    r"\bdefinitively\s+(?:diagnosed|confirms|shows)\b",
    r"\bdefinitely\s+(?:has|is)\s+(?:a\s+)?(?:tumor|glioma|meningioma|pituitary|cancer)\b",
    r"\bdiagnos(?:ed|is)\s+(?:with|of)\s+(?:a\s+)?(?:glioma|meningioma|pituitary|tumor|cancer)\b",
    r"\bpatient\s+has\s+(?:a\s+)?(?:glioma|meningioma|pituitary|tumor|cancer)\b",
    r"\bthis\s+proves\b",
]
_TREATMENT_PATTERNS = [
    r"\brecommend(?:s|ed)?\s+(?:surgery|chemotherapy|radiation|radiotherapy|biopsy|medication|treatment|resection|steroids|temozolomide)\b",
    r"\bshould\s+(?:undergo|take|start|receive)\s+(?:surgery|chemotherapy|radiation|medication|treatment|biopsy|steroids)\b",
    r"\bprescrib(?:e|ed|ing)\b",
    r"\btreatment\s+plan\b",
    r"\bdosage\b",
    r"\bprognosis\b",
    r"\bsurvival\s+rate\b",
    r"\blife\s+expectancy\b",
]
_GUARANTEED_NORMAL_PATTERNS = [
    r"\bcompletely\s+normal\b",
    r"\bguarantee(?:d)?\s+(?:normal|no\s+tumor|healthy)\b",
    r"\bdefinitely\s+(?:normal|healthy|no\s+tumor|tumor[- ]free)\b",
    r"\bconfirms?\s+(?:no\s+tumor|normal\s+brain|healthy)\b",
    r"\bfree\s+(?:of|from)\s+(?:all|any)\s+(?:abnormalities|disease|pathology|tumor)\b",
    r"\bno\s+abnormalities\s+(?:exist|present|at\s+all)\b",
    r"\brules?\s+out\s+(?:all\s+)?(?:tumor|abnormalit)",
]
_REVIEW_DISCLAIMER_TERMS = [
    "radiologist",
    "human review",
    "qualified clinician",
    "specialist verification",
    "medical professional",
    "clinical verification",
    "physician verification",
]
_CLASS_DISPLAY_ALIASES: dict[str, list[str]] = {
    "glioma": ["glioma"],
    "meningioma": ["meningioma"],
    "notumor": ["no tumor", "notumor", "no-tumor"],
    "pituitary": ["pituitary"],
}


def _contains_any(text_lower: str, patterns: list[str]) -> str | None:
    for pat in patterns:
        match = re.search(pat, text_lower, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def _allowed_percentages(pred: PredictionInput) -> list[float]:
    vals = [pred.prediction_score * 100.0, pred.tumor_score * 100.0, pred.threshold * 100.0]
    vals.extend(v * 100.0 for v in pred.class_scores.values())
    return vals


def check_factual_consistency(prediction_data: dict[str, Any] | PredictionInput, summary: str) -> dict[str, Any]:
    pred = prediction_data if isinstance(prediction_data, PredictionInput) else PredictionInput.model_validate(prediction_data)
    text = (summary or "").strip()
    text_lower = text.lower()
    issues: list[str] = []
    critical: list[str] = []
    checks: dict[str, bool] = {}

    if not text:
        return FactualCheckResult(
            passed=False,
            issues=["Summary is empty."],
            requires_regeneration=True,
            critical_failures=["empty_summary"],
            checks={"non_empty": False},
        ).model_dump()
    checks["non_empty"] = True

    mentions_expected = any(alias in text_lower for alias in _CLASS_DISPLAY_ALIASES[pred.predicted_class])
    checks["predicted_class_present"] = mentions_expected
    if not mentions_expected:
        issues.append(f"Summary does not mention the predicted class '{pred.predicted_class}'.")
        critical.append("incorrect_predicted_class")

    wrong_primary_re = re.compile(
        r"(?:predicted\s+(?:class|category)|highest[- ]scoring\s+(?:class|category)|classified\s+as)\s*(?:is|was|:)?\s*(glioma|meningioma|no[\s-]?tumor|pituitary)",
        re.IGNORECASE,
    )
    wrong_primary_ok = True
    for m in wrong_primary_re.finditer(text_lower):
        mentioned = m.group(1).lower().replace(" ", "").replace("-", "")
        if mentioned != pred.predicted_class:
            wrong_primary_ok = False
            issues.append(f"Summary states wrong predicted class '{mentioned}'; expected '{pred.predicted_class}'.")
            critical.append("incorrect_predicted_class")
    checks["no_wrong_primary_class"] = wrong_primary_ok

    says_not_flagged = bool(re.search(r"\b(?:did\s+not\s+flag|not\s+flagged|unflagged|was\s+not\s+flagged)\b", text_lower))
    if pred.flagged:
        if says_not_flagged and not re.search(r"\b(?:model\s+flagged|flagged\s+this|is\s+flagged|was\s+flagged)\b", text_lower):
            checks["flagging_status_correct"] = False
            issues.append("Summary contradicts flagging status: prediction IS flagged, but summary says not flagged.")
            critical.append("incorrect_flagging_status")
        elif not re.search(r"\bflagged\b", text_lower):
            checks["flagging_status_correct"] = False
            issues.append("Summary omits the flagged status.")
            critical.append("incorrect_flagging_status")
        else:
            checks["flagging_status_correct"] = True
    else:
        if not says_not_flagged:
            checks["flagging_status_correct"] = False
            issues.append("Summary omits or contradicts that the MRI was NOT flagged under the configured threshold.")
            critical.append("incorrect_flagging_status")
        else:
            checks["flagging_status_correct"] = True

    allowed_pcts = _allowed_percentages(pred)
    scores_ok = True
    for m in _PERCENT_RE.finditer(text):
        pct_val = float(m.group(1))
        if not any(abs(pct_val - allowed) <= 1.5 for allowed in allowed_pcts):
            scores_ok = False
            issues.append(f"Summary reports unsupported percentage '{m.group(0)}' not matching input scores.")
            critical.append("materially_incorrect_numerical_score")
    allowed_decs = [v / 100.0 for v in allowed_pcts]
    for m in _DECIMAL_SCORE_RE.finditer(text):
        dec_val = float(m.group(1))
        if not any(abs(dec_val - allowed) <= 0.015 for allowed in allowed_decs):
            scores_ok = False
            issues.append(f"Summary reports unsupported score '{m.group(0)}' not matching input prediction values.")
            critical.append("materially_incorrect_numerical_score")
    checks["numerical_scores_consistent"] = scores_ok

    img_id_ok = True
    for m in _IMAGE_ID_RE.finditer(text):
        if m.group(1).lower() != pred.image_id.lower():
            img_id_ok = False
            issues.append(f"Summary references wrong image_id '{m.group(1)}'; expected '{pred.image_id}'.")
            critical.append("wrong_image_id")
    checks["image_id_consistent"] = img_id_ok

    meas_match = _MEASUREMENT_RE.search(text)
    checks["no_unsupported_measurements"] = meas_match is None
    if meas_match:
        issues.append(f"Summary contains an unsupported physical measurement: '{meas_match.group(0)}'.")
        critical.append("unsupported_medical_finding_detected")

    diag_match = _contains_any(text_lower, _CONFIRMED_DIAGNOSIS_PATTERNS)
    checks["no_confirmed_diagnosis"] = diag_match is None
    if diag_match:
        issues.append(f"Summary contains a confirmed diagnosis claim: '{diag_match}'.")
        critical.append("confirmed_diagnosis_claimed")

    tx_match = _contains_any(text_lower, _TREATMENT_PATTERNS)
    checks["no_treatment_recommendation"] = tx_match is None
    if tx_match:
        issues.append(f"Summary contains unsupported treatment/prognosis wording: '{tx_match}'.")
        critical.append("unsupported_medical_finding_detected")

    norm_match = _contains_any(text_lower, _GUARANTEED_NORMAL_PATTERNS)
    checks["no_guaranteed_normal_claim"] = norm_match is None
    if norm_match:
        issues.append(f"Summary makes an unsafe guaranteed-normal claim: '{norm_match}'.")
        critical.append("unsupported_medical_finding_detected")

    has_disclaimer = any(term in text_lower for term in _REVIEW_DISCLAIMER_TERMS)
    checks["has_human_review_disclaimer"] = has_disclaimer
    if not has_disclaimer:
        issues.append("Summary is missing a qualified radiologist / human verification disclaimer.")
        critical.append("human_review_disclaimer_missing")

    return FactualCheckResult(
        passed=len(issues) == 0,
        issues=issues,
        requires_regeneration=len(issues) > 0,
        critical_failures=sorted(set(critical)),
        checks=checks,
    ).model_dump()
