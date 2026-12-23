"""Human / radiologist review workflow service.

Enforces mandatory manual review tracking and preserves the original AI
summary whenever a reviewer edits it. Note: prototype actions do not enforce
production authentication/authorization.
"""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional, Tuple

from sqlalchemy.orm import Session

from backend.database import crud
from backend.database.models import HumanReview
from backend.utils.exceptions import InvalidInputError, ResourceNotFoundError
from backend.utils.validators import validate_identifier, validate_review_status

logger = logging.getLogger(__name__)


class ReviewService:
    """Manages radiologist review actions for AI analysis results."""

    def submit_review(
        self,
        db: Session,
        *,
        analysis_id: str,
        review_status: str,
        corrected_summary: Optional[str] = None,
        reviewer_comments: Optional[str] = None,
    ) -> HumanReview:
        """Record a radiologist review (accepted, rejected, or corrected).

        Always preserves the original AI-generated summary if one exists.
        """
        safe_analysis_id = validate_identifier(analysis_id, "analysis_id")
        normalized_status = validate_review_status(review_status)
        if normalized_status == "pending":
            raise InvalidInputError(
                "Submitted review_status must be one of: accepted, rejected, corrected."
            )

        analysis = crud.get_analysis_result(db, safe_analysis_id)
        if not analysis:
            raise ResourceNotFoundError(
                f"Analysis '{safe_analysis_id}' was not found."
            )

        cleaned_corrected = corrected_summary.strip() if corrected_summary else None
        if normalized_status == "corrected" and not cleaned_corrected:
            raise InvalidInputError(
                "corrected_summary is required when review_status is 'corrected'."
            )

        latest_summary = crud.get_latest_summary_for_analysis(db, safe_analysis_id)
        original_summary = (
            latest_summary.generated_summary if latest_summary else None
        )

        review_id = f"REV_{uuid.uuid4().hex[:12].upper()}"
        review = crud.create_human_review(
            db,
            review_id=review_id,
            analysis_id=safe_analysis_id,
            original_summary=original_summary,
            corrected_summary=cleaned_corrected,
            reviewer_comments=reviewer_comments.strip() if reviewer_comments else None,
            review_status=normalized_status,
        )
        logger.info(
            "Prototype review logged: review_id=%s analysis_id=%s status=%s",
            review_id,
            safe_analysis_id,
            normalized_status,
        )
        return review

    def get_review(self, db: Session, review_id: str) -> HumanReview:
        safe_id = validate_identifier(review_id, "review_id")
        review = crud.get_human_review(db, safe_id)
        if not review:
            raise ResourceNotFoundError(f"Review '{safe_id}' was not found.")
        return review

    def list_reviews(
        self,
        db: Session,
        *,
        analysis_id: Optional[str] = None,
        review_status: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[HumanReview], int]:
        safe_analysis = (
            validate_identifier(analysis_id, "analysis_id") if analysis_id else None
        )
        normalized_status = (
            validate_review_status(review_status) if review_status else None
        )
        page_size = min(max(page_size, 1), 100)
        offset = (max(page, 1) - 1) * page_size
        return crud.list_human_reviews(
            db,
            analysis_id=safe_analysis,
            review_status=normalized_status,
            offset=offset,
            limit=page_size,
        )
