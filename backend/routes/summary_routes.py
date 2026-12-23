"""Preliminary AI summary generation and LLM-as-Judge evaluation routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.database import crud
from backend.database.connection import get_db
from backend.routes import get_summary_service, serialize_evaluation, serialize_summary
from backend.schemas import (
    SummaryEvaluateRequest,
    SummaryEvaluationResponse,
    SummaryGenerateRequest,
    SummaryResponse,
)
from backend.services.summary_service import SummaryService
from backend.utils.exceptions import ResourceNotFoundError
from backend.utils.permissions import require_verified_doctor_if_enforced
from backend.utils.validators import validate_identifier

router = APIRouter(
    tags=["Summaries & LLM Judge"],
    dependencies=[Depends(require_verified_doctor_if_enforced)],
)


@router.post(
    "/summaries/generate",
    response_model=SummaryResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_summary(
    payload: SummaryGenerateRequest,
    db: Session = Depends(get_db),
    summary_service: SummaryService = Depends(get_summary_service),
) -> SummaryResponse:
    """Generate and persist a cautious preliminary summary for an analysis."""
    record = summary_service.generate_summary(db, payload.analysis_id)
    return serialize_summary(record)


@router.get("/summaries/{summary_id}", response_model=SummaryResponse)
def get_summary(
    summary_id: str,
    db: Session = Depends(get_db),
) -> SummaryResponse:
    """Retrieve a stored AI summary by summary ID."""
    safe_id = validate_identifier(summary_id, "summary_id")
    record = crud.get_ai_summary(db, safe_id)
    if not record:
        raise ResourceNotFoundError(f"Summary '{safe_id}' was not found.")
    return serialize_summary(record)


@router.post(
    "/summaries/evaluate",
    response_model=SummaryEvaluationResponse,
    status_code=status.HTTP_201_CREATED,
)
def evaluate_summary(
    payload: SummaryEvaluateRequest,
    db: Session = Depends(get_db),
    summary_service: SummaryService = Depends(get_summary_service),
) -> SummaryEvaluationResponse:
    """Evaluate a stored summary using LLM-as-Judge and deterministic checks."""
    record = summary_service.evaluate_summary(db, payload.summary_id)
    return serialize_evaluation(record)
