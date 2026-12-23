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

router = APIRouter(tags=["Human Reviews"])


@router.post(
    "/reviews",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_review(
    payload: ReviewCreateRequest,
    db: Session = Depends(get_db),
    review_service: ReviewService = Depends(get_review_service),
) -> ReviewResponse:
    """Submit a radiologist review (accepted, rejected, or corrected).

    Preserves the original AI summary when edited. Prototype functionality only
    without production authentication/authorization.
    """
    record = review_service.submit_review(
        db,
        analysis_id=payload.analysis_id,
        review_status=payload.review_status,
        corrected_summary=payload.corrected_summary,
        reviewer_comments=payload.reviewer_comments,
    )
    return serialize_review(record)


@router.get("/reviews", response_model=PaginatedReviewsResponse)
def list_reviews(
    analysis_id: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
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
    db: Session = Depends(get_db),
    review_service: ReviewService = Depends(get_review_service),
) -> ReviewResponse:
    """Retrieve a single human review record by review ID."""
    record = review_service.get_review(db, review_id)
    return serialize_review(record)
