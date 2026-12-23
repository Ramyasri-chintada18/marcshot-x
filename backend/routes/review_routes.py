"""Radiologist / human review workflow routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.routes import calc_total_pages, get_review_service, serialize_review
from backend.schemas import (
    PaginatedReviewsResponse,
    ReviewCreateRequest,
    ReviewResponse,
)
from backend.services.review_service import ReviewService

from backend.utils.permissions import (
    AuthContext,
    record_audit_log,
    require_verified_doctor_if_enforced,
    verify_analysis_access_for_doctor,
)
from backend.database import crud

router = APIRouter(tags=["Human Reviews"])


@router.post(
    "/reviews",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_review(
    payload: ReviewCreateRequest,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    review_service: ReviewService = Depends(get_review_service),
) -> ReviewResponse:
    """Submit a radiologist review (accepted, rejected, or corrected).

    Preserves the original AI summary when edited.
    """
    if auth:
        analysis = crud.get_analysis_result(db, payload.analysis_id)
        if analysis:
            verify_analysis_access_for_doctor(db, auth, analysis)
    record = review_service.submit_review(
        db,
        analysis_id=payload.analysis_id,
        review_status=payload.review_status,
        corrected_summary=payload.corrected_summary,
        reviewer_comments=payload.reviewer_comments,
    )
    if auth:
        record.reviewer_user_id = auth.user.id
        record.hospital_id = auth.active_hospital_id
        db.commit()
        db.refresh(record)
        record_audit_log(
            db,
            action="review_submitted",
            resource_type="human_review",
            resource_id=record.review_id,
            user_id=auth.user.id,
            hospital_id=auth.active_hospital_id,
            details={"analysis_id": payload.analysis_id, "review_status": payload.review_status},
        )
    return serialize_review(record)


@router.get("/reviews", response_model=PaginatedReviewsResponse)
def list_reviews(
    analysis_id: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    review_service: ReviewService = Depends(get_review_service),
) -> PaginatedReviewsResponse:
    """Retrieve radiologist review history with optional filtering and pagination."""
    items, total = review_service.list_reviews(
        db,
        analysis_id=analysis_id,
        review_status=review_status,
        page=page,
        page_size=page_size,
    )
    return PaginatedReviewsResponse(
        items=[serialize_review(rec) for rec in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=calc_total_pages(total, page_size),
    )


@router.get("/reviews/{review_id}", response_model=ReviewResponse)
def get_review(
    review_id: str,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    review_service: ReviewService = Depends(get_review_service),
) -> ReviewResponse:
    """Retrieve a single human review record by review ID."""
    record = review_service.get_review(db, review_id)
    return serialize_review(record)
