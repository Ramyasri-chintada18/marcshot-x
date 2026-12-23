"""Dynamic dashboard statistics route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.database import crud
from backend.database.connection import get_db
from backend.routes import (
    get_app_settings,
    get_evaluation_service,
    get_image_service,
    serialize_analysis,
)
from backend.schemas import AverageSummaryScores, DashboardStatisticsResponse
from backend.services.evaluation_service import EvaluationService
from backend.services.image_service import ImageService

from typing import Optional
from backend.utils.permissions import AuthContext, require_doctor_or_admin_if_enforced

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard/statistics", response_model=DashboardStatisticsResponse)
def get_dashboard_statistics(
    include_mock: bool = Query(
        default=False,
        description="Defaults to false so mock development records do not pollute real metrics.",
    ),
    auth: Optional[AuthContext] = Depends(require_doctor_or_admin_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    image_service: ImageService = Depends(get_image_service),
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> DashboardStatisticsResponse:
    """Compute live dashboard statistics from database records and real evaluation artifacts."""
    dataset_stats = image_service.get_dataset_statistics(db)
    agg = crud.get_dashboard_db_aggregates(db, include_mock=include_mock)
    model_eval = evaluation_service.get_model_evaluation()
    summary_avgs = crud.get_average_summary_scores(db, include_mock=include_mock)

    eval_metrics_payload = None
    if model_eval["available"]:
        eval_metrics_payload = {
            "classification": model_eval["classification_metrics"],
            "flagging": model_eval["flagging_metrics"],
            "evaluated_images": model_eval["evaluated_images"],
        }

    # Super Admin receives aggregate metrics only (no private patient MRI analyses)
    recent_analyses = (
        []
        if (auth and auth.role == "super_admin")
        else [serialize_analysis(rec, settings) for rec in agg["recent_analyses"]]
    )

    return DashboardStatisticsResponse(
        total_dataset_images=int(dataset_stats["total_images"]),
        total_analyzed_images=agg["total_analyzed_images"],
        total_flagged_images=agg["total_flagged_images"],
        total_unflagged_images=agg["total_unflagged_images"],
        pending_reviews=agg["pending_reviews"],
        accepted_reviews=agg["accepted_reviews"],
        rejected_reviews=agg["rejected_reviews"],
        corrected_reviews=agg["corrected_reviews"],
        prediction_distribution=agg["prediction_distribution"],
        model_evaluation_metrics=eval_metrics_payload,
        average_summary_scores=AverageSummaryScores(**summary_avgs),
        recent_analyses=recent_analyses,
        includes_mock_records=include_mock,
        mock_mode=settings.mock_mode,
    )
