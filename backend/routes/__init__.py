"""API route package with shared serializer and service dependency helpers."""

from __future__ import annotations

import math
from typing import Optional

from fastapi import Request

from backend.config import (
    HEATMAP_DISCLAIMER,
    JUDGE_DISCLAIMER,
    PREDICTION_DISCLAIMER,
    PROTOTYPE_REVIEW_NOTICE,
    SUMMARY_DISCLAIMER,
    Settings,
    get_settings,
)
from backend.database.models import (
    AISummary,
    AnalysisResult,
    HumanReview,
    SummaryEvaluation,
)
from backend.schemas import (
    PredictionResponse,
    ReviewResponse,
    SummaryEvaluationResponse,
    SummaryResponse,
)
from backend.services.evaluation_service import EvaluationService
from backend.services.gradcam_service import GradCAMService
from backend.services.image_service import ImageService
from backend.services.model_service import ModelService
from backend.services.review_service import ReviewService
from backend.services.summary_service import SummaryService


def get_app_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def get_image_service(request: Request) -> ImageService:
    return request.app.state.image_service


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_gradcam_service(request: Request) -> GradCAMService:
    return request.app.state.gradcam_service


def get_summary_service(request: Request) -> SummaryService:
    return request.app.state.summary_service


def get_evaluation_service(request: Request) -> EvaluationService:
    return request.app.state.evaluation_service


def get_review_service(request: Request) -> ReviewService:
    return request.app.state.review_service


def calc_total_pages(total: int, page_size: int) -> int:
    if total <= 0 or page_size <= 0:
        return 0
    return int(math.ceil(total / page_size))


def serialize_analysis(
    record: AnalysisResult,
    settings: Settings,
    flagging_threshold: Optional[float] = None,
) -> PredictionResponse:
    heatmap_url = (
        f"{settings.api_prefix}/heatmaps/{record.analysis_id}"
        if record.heatmap_path
        else None
    )
    threshold = (
        flagging_threshold
        if flagging_threshold is not None
        else settings.get_effective_flagging_threshold()
    )
    return PredictionResponse(
        analysis_id=record.analysis_id,
        image_id=record.image_id,
        predicted_class=record.predicted_class,
        prediction_score=round(float(record.prediction_score), 4),
        tumor_score=round(float(record.tumor_score), 4),
        flagged=bool(record.flagged),
        class_scores=record.class_scores or {},
        flagging_threshold=threshold,
        model_version=record.model_version,
        inference_time_ms=round(float(record.inference_time), 2),
        heatmap_url=heatmap_url,
        heatmap_disclaimer=HEATMAP_DISCLAIMER if heatmap_url else None,
        review_status=record.review_status,  # type: ignore[arg-type]
        disclaimer=PREDICTION_DISCLAIMER,
        mock=bool(record.is_mock),
        created_at=record.created_at,
    )


def serialize_summary(record: AISummary) -> SummaryResponse:
    return SummaryResponse(
        summary_id=record.summary_id,
        analysis_id=record.analysis_id,
        generated_summary=record.generated_summary,
        model_name=record.model_name,
        disclaimer=SUMMARY_DISCLAIMER,
        mock=bool(record.is_mock),
        created_at=record.created_at,
    )


def serialize_evaluation(record: SummaryEvaluation) -> SummaryEvaluationResponse:
    details = record.evaluation_details or {}
    return SummaryEvaluationResponse(
        evaluation_id=record.evaluation_id,
        summary_id=record.summary_id,
        accuracy=record.accuracy_score,
        completeness=record.completeness_score,
        no_invented_findings=record.no_invented_findings_score,
        clarity=record.clarity_score,
        cautious_wording=record.cautious_wording_score,
        total_score=record.total_score,
        max_score=int(details.get("max_score", 25)),
        unsupported_claims=list(details.get("unsupported_claims", [])),
        manual_review_required=bool(details.get("manual_review_required", True)),
        factual_checks=dict(details.get("factual_checks", {})),
        evaluator=str(details.get("evaluator", "unspecified")),
        disclaimer=str(details.get("disclaimer", JUDGE_DISCLAIMER)),
        mock=bool(record.is_mock),
        created_at=record.created_at,
    )


def serialize_review(record: HumanReview) -> ReviewResponse:
    return ReviewResponse(
        review_id=record.review_id,
        analysis_id=record.analysis_id,
        original_summary=record.original_summary,
        corrected_summary=record.corrected_summary,
        reviewer_comments=record.reviewer_comments,
        review_status=record.review_status,  # type: ignore[arg-type]
        reviewed_at=record.reviewed_at,
        notice=PROTOTYPE_REVIEW_NOTICE,
    )
