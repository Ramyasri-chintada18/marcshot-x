"""Pydantic v2 schemas validating predictions, summaries, factual checks, and judge outputs."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from generative_ai.config import (
    CLASS_SCORE_SUM_TOLERANCE,
    NORMAL_CLASS,
    SUPPORTED_CLASSES,
    TUMOR_CLASSES,
    TUMOR_SCORE_TOLERANCE,
)


def _normalize_class_key(value: str) -> str:
    return str(value).strip().lower().replace(" ", "")


class PredictionInput(BaseModel):
    """Strictly validated prediction payload received from Member 2 (never includes ground truth)."""

    model_config = ConfigDict(extra="ignore")

    image_id: str = Field(..., min_length=1, max_length=128)
    predicted_class: str
    prediction_score: float = Field(..., ge=0.0, le=1.0)
    tumor_score: float = Field(..., ge=0.0, le=1.0)
    flagged: bool
    threshold: float = Field(..., ge=0.0, le=1.0)
    class_scores: dict[str, float]
    model_version: str = Field(..., min_length=1, max_length=64)
    review_status: str = Field(default="pending")
    mock: bool = Field(default=False)

    @field_validator("predicted_class")
    @classmethod
    def validate_predicted_class(cls, value: str) -> str:
        norm = _normalize_class_key(value)
        if norm not in SUPPORTED_CLASSES:
            raise ValueError(
                f"Unsupported predicted_class '{value}'. Expected one of {SUPPORTED_CLASSES}."
            )
        return norm

    @field_validator("prediction_score", "tumor_score", "threshold")
    @classmethod
    def validate_finite_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"Score must be finite, got {value}.")
        return float(value)

    @field_validator("class_scores")
    @classmethod
    def validate_class_scores(cls, scores: dict[str, float]) -> dict[str, float]:
        normalized: dict[str, float] = {}
        for k, v in scores.items():
            nk = _normalize_class_key(k)
            fv = float(v)
            if not math.isfinite(fv) or not (0.0 <= fv <= 1.0):
                raise ValueError(f"class_scores['{k}'] must be finite in [0, 1], got {v}.")
            normalized[nk] = fv
        if set(normalized.keys()) != set(SUPPORTED_CLASSES):
            raise ValueError(
                f"class_scores keys must be exactly {set(SUPPORTED_CLASSES)}, got {set(normalized.keys())}."
            )
        return normalized

    @model_validator(mode="after")
    def validate_cross_field_consistency(self) -> "PredictionInput":
        # 1. Class scores sum approximately to 1.0
        total = sum(self.class_scores.values())
        if abs(total - 1.0) > CLASS_SCORE_SUM_TOLERANCE:
            raise ValueError(
                f"class_scores must sum to ~1.0 (±{CLASS_SCORE_SUM_TOLERANCE}), got {total:.4f}."
            )

        # 2. predicted_class must match the highest-scoring class
        top_class = max(self.class_scores, key=lambda k: self.class_scores[k])
        top_score = self.class_scores[top_class]
        if self.predicted_class != top_class and abs(self.class_scores[self.predicted_class] - top_score) > 1e-4:
            raise ValueError(
                f"predicted_class '{self.predicted_class}' does not match highest class score "
                f"('{top_class}'={top_score:.4f})."
            )

        # 3. prediction_score must match class_scores[predicted_class]
        if abs(self.prediction_score - self.class_scores[self.predicted_class]) > 0.01:
            raise ValueError(
                f"prediction_score ({self.prediction_score:.4f}) disagrees with "
                f"class_scores['{self.predicted_class}'] ({self.class_scores[self.predicted_class]:.4f})."
            )

        # 4. tumor_score must equal sum of tumor class scores
        expected_tumor_score = sum(self.class_scores[k] for k in TUMOR_CLASSES)
        if abs(self.tumor_score - expected_tumor_score) > TUMOR_SCORE_TOLERANCE:
            raise ValueError(
                f"tumor_score ({self.tumor_score:.4f}) disagrees with sum of tumor class scores "
                f"({expected_tumor_score:.4f})."
            )

        # 5. flagging status must agree with tumor_score >= threshold
        expected_flagged = self.tumor_score >= self.threshold
        if self.flagged != expected_flagged:
            raise ValueError(
                f"flagged ({self.flagged}) contradicts tumor_score ({self.tumor_score:.4f}) "
                f"vs threshold ({self.threshold:.4f}); expected {expected_flagged}."
            )

        return self

    def is_normal_prediction(self) -> bool:
        return self.predicted_class == NORMAL_CLASS


class FactualCheckResult(BaseModel):
    """Result from deterministic factual consistency checks."""

    passed: bool
    issues: list[str] = Field(default_factory=list)
    requires_regeneration: bool = False
    critical_failures: list[str] = Field(default_factory=list)
    checks: dict[str, bool] = Field(default_factory=dict)


class HallucinationReport(BaseModel):
    """Combined deterministic + optional LLM claim evaluation report."""

    hallucination_detected: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    categories_triggered: list[str] = Field(default_factory=list)
    severity: Literal["none", "low", "medium", "high", "critical"] = "none"
    recommended_action: Literal[
        "proceed_to_review",
        "regenerate_summary",
        "block_manual_review_required",
    ] = "proceed_to_review"
    detection_method: str = "deterministic_only"
    limitation_note: str = (
        "Automated checks cannot guarantee detection of every possible hallucination; "
        "qualified radiologist verification remains mandatory."
    )
    mock: bool = False


class SummaryResponse(BaseModel):
    """Structured summary output ready for Member 4 (FastAPI backend)."""

    image_id: str
    summary: str
    predicted_class: str
    prediction_score: float
    tumor_score: float
    flagged: bool
    threshold: float
    review_status: str = "pending"
    human_review_required: bool = True
    blocked: bool = False
    regeneration_attempts: int = 0
    prompt_type: str = "flagged"
    factual_check: dict[str, Any] | None = None
    rejected_drafts: list[str] = Field(default_factory=list)
    model_used: str = "mock"
    generation_time_ms: float = 0.0
    mock: bool = False


class JudgeResult(BaseModel):
    """Structured LLM-as-Judge evaluation with programmatically computed totals."""

    accuracy: int = Field(..., ge=0, le=5)
    completeness: int = Field(..., ge=0, le=5)
    no_invented_findings: int = Field(..., ge=0, le=5)
    clarity: int = Field(..., ge=0, le=5)
    cautious_wording: int = Field(..., ge=0, le=5)
    total_score: int = Field(..., ge=0, le=25)
    max_score: int = Field(default=25)
    percentage: float = Field(..., ge=0.0, le=100.0)
    unsupported_claims: list[str] = Field(default_factory=list)
    evaluation_reason: str = Field(..., min_length=1)
    quality_gate_status: Literal["PASS", "REVISE", "FAIL"] = "FAIL"
    quality_gate_reasons: list[str] = Field(default_factory=list)
    manual_review_required: bool = True
    judge_model_used: str = "mock"
    evaluation_time_ms: float = 0.0
    mock: bool = False

    @model_validator(mode="before")
    @classmethod
    def compute_totals(cls, data: Any) -> Any:
        if isinstance(data, dict):
            keys = ("accuracy", "completeness", "no_invented_findings", "clarity", "cautious_wording")
            if all(k in data for k in keys):
                total = sum(int(data[k]) for k in keys)
                data["total_score"] = total
                data["max_score"] = 25
                data["percentage"] = round((total / 25.0) * 100.0, 2)
        return data
