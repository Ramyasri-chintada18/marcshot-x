"""Model evaluation metrics, confusion matrix, and summary evaluation routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.routes import get_evaluation_service, serialize_evaluation
from backend.schemas import (
    AverageSummaryScores,
    ModelEvaluationResponse,
    SummaryEvaluationReportResponse,
)
from backend.services.evaluation_service import EvaluationService

from backend.utils.permissions import require_doctor_or_admin_if_enforced

router = APIRouter(
    tags=["Evaluation"],
    dependencies=[Depends(require_doctor_or_admin_if_enforced)],
)


@router.get("/evaluation/model", response_model=ModelEvaluationResponse)
def get_model_evaluation(
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> ModelEvaluationResponse:
    """Return actual held-out test metrics from ``evaluation/results/``."""
    data = evaluation_service.get_model_evaluation()
    return ModelEvaluationResponse(**data)


@router.get("/evaluation/confusion-matrix")
def get_confusion_matrix(
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> FileResponse:
    """Serve the generated confusion matrix PNG plot."""
    cm_path = evaluation_service.get_confusion_matrix_path()
    return FileResponse(path=str(cm_path), media_type="image/png")


@router.get("/evaluation/summaries", response_model=SummaryEvaluationReportResponse)
def get_summary_evaluations(
    include_mock: bool = Query(
        default=False,
        description="Defaults to false so real evaluation metrics stay separated from mock records.",
    ),
    db: Session = Depends(get_db),
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> SummaryEvaluationReportResponse:
    """Return aggregated summary evaluation rubric scores."""
    report = evaluation_service.get_summary_evaluation_report(
        db, include_mock=include_mock
    )
    return SummaryEvaluationReportResponse(
        available=report["available"],
        average_scores=AverageSummaryScores(**report["average_scores"]),
        offline_summary_scores=report["offline_summary_scores"],
        recent_evaluations=[
            serialize_evaluation(rec) for rec in report["recent_evaluations"]
        ],
        includes_mock_records=include_mock,
    )
