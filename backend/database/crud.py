"""Reusable CRUD and aggregation operations for NeuroAssist AI database."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.database.models import (
    AISummary,
    AnalysisResult,
    HumanReview,
    MRIImage,
    SummaryEvaluation,
)


def _commit_or_rollback(db: Session) -> None:
    """Commit transaction safely, rolling back on failure."""
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise


# ---------------------------------------------------------------------------
# MRI Images
# ---------------------------------------------------------------------------

def upsert_mri_image(
    db: Session,
    image_id: str,
    image_path: str,
    dataset_split: str,
) -> MRIImage:
    """Insert or update an MRI image metadata record."""
    existing = db.get(MRIImage, image_id)
    if existing:
        existing.image_path = image_path
        existing.dataset_split = dataset_split
        _commit_or_rollback(db)
        db.refresh(existing)
        return existing

    record = MRIImage(
        image_id=image_id,
        image_path=image_path,
        dataset_split=dataset_split,
    )
    db.add(record)
    _commit_or_rollback(db)
    db.refresh(record)
    return record


def get_mri_image(
    db: Session, image_id: str, *, include_mock: bool = False
) -> Optional[MRIImage]:
    """Retrieve a single MRI image record by ID (excludes mock placeholders by default)."""
    record = db.get(MRIImage, image_id)
    if record is None:
        return None
    if not include_mock and record.dataset_split == "mock":
        return None
    return record


def list_mri_images(
    db: Session,
    dataset_split: Optional[str] = None,
    *,
    include_mock: bool = False,
    offset: int = 0,
    limit: int = 20,
) -> Tuple[List[MRIImage], int]:
    """List MRI image records with optional split filter and pagination."""
    offset = max(offset, 0)
    limit = max(limit, 1)
    stmt = select(MRIImage)
    count_stmt = select(func.count()).select_from(MRIImage)
    if not include_mock:
        stmt = stmt.where(MRIImage.dataset_split != "mock")
        count_stmt = count_stmt.where(MRIImage.dataset_split != "mock")
    if dataset_split:
        stmt = stmt.where(MRIImage.dataset_split == dataset_split)
        count_stmt = count_stmt.where(MRIImage.dataset_split == dataset_split)

    total = db.scalar(count_stmt) or 0
    items = (
        db.scalars(stmt.order_by(MRIImage.image_id).offset(offset).limit(limit))
        .all()
    )
    return list(items), int(total)


def count_mri_images_by_split(
    db: Session, *, include_mock: bool = False
) -> Dict[str, int]:
    """Return image counts grouped by dataset split."""
    stmt = select(MRIImage.dataset_split, func.count())
    if not include_mock:
        stmt = stmt.where(MRIImage.dataset_split != "mock")
    rows = db.execute(stmt.group_by(MRIImage.dataset_split)).all()
    return {str(split): int(count) for split, count in rows}


# ---------------------------------------------------------------------------
# Analysis Results
# ---------------------------------------------------------------------------

def create_analysis_result(
    db: Session,
    *,
    analysis_id: str,
    image_id: str,
    predicted_class: str,
    prediction_score: float,
    tumor_score: float,
    flagged: bool,
    class_scores: Dict[str, float],
    model_version: str,
    heatmap_path: Optional[str],
    inference_time: float,
    is_mock: bool = False,
    review_status: str = "pending",
    hospital_id: Optional[int] = None,
    patient_id: Optional[int] = None,
    doctor_id: Optional[int] = None,
) -> AnalysisResult:
    """Persist a new analysis result record."""
    record = AnalysisResult(
        analysis_id=analysis_id,
        image_id=image_id,
        hospital_id=hospital_id,
        patient_id=patient_id,
        doctor_id=doctor_id,
        predicted_class=predicted_class,
        prediction_score=prediction_score,
        tumor_score=tumor_score,
        flagged=flagged,
        class_scores=class_scores,
        model_version=model_version,
        heatmap_path=heatmap_path,
        inference_time=inference_time,
        is_mock=is_mock,
        review_status=review_status,
    )
    db.add(record)
    _commit_or_rollback(db)
    db.refresh(record)
    return record


def update_analysis_heatmap(
    db: Session, analysis_id: str, heatmap_path: str
) -> Optional[AnalysisResult]:
    """Attach a generated Grad-CAM heatmap path to an analysis record."""
    record = db.get(AnalysisResult, analysis_id)
    if not record:
        return None
    record.heatmap_path = heatmap_path
    _commit_or_rollback(db)
    db.refresh(record)
    return record


def get_analysis_result(
    db: Session, analysis_id: str
) -> Optional[AnalysisResult]:
    """Fetch an analysis record with related summaries, evaluations, and reviews."""
    stmt = (
        select(AnalysisResult)
        .options(
            selectinload(AnalysisResult.summaries).selectinload(
                AISummary.evaluations
            ),
            selectinload(AnalysisResult.reviews),
        )
        .where(AnalysisResult.analysis_id == analysis_id)
    )
    return db.scalars(stmt).first()


def list_analysis_results(
    db: Session,
    *,
    image_id: Optional[str] = None,
    hospital_id: Optional[int] = None,
    patient_id: Optional[int] = None,
    flagged: Optional[bool] = None,
    review_status: Optional[str] = None,
    include_mock: bool = True,
    offset: int = 0,
    limit: int = 20,
) -> Tuple[List[AnalysisResult], int]:
    """List analyses with optional filtering and pagination."""
    stmt = select(AnalysisResult)
    count_stmt = select(func.count()).select_from(AnalysisResult)

    if image_id:
        stmt = stmt.where(AnalysisResult.image_id == image_id)
        count_stmt = count_stmt.where(AnalysisResult.image_id == image_id)
    if hospital_id is not None:
        stmt = stmt.where(AnalysisResult.hospital_id == hospital_id)
        count_stmt = count_stmt.where(AnalysisResult.hospital_id == hospital_id)
    if patient_id is not None:
        stmt = stmt.where(AnalysisResult.patient_id == patient_id)
        count_stmt = count_stmt.where(AnalysisResult.patient_id == patient_id)
    if flagged is not None:
        stmt = stmt.where(AnalysisResult.flagged == flagged)
        count_stmt = count_stmt.where(AnalysisResult.flagged == flagged)
    if review_status:
        stmt = stmt.where(AnalysisResult.review_status == review_status)
        count_stmt = count_stmt.where(AnalysisResult.review_status == review_status)
    if not include_mock:
        stmt = stmt.where(AnalysisResult.is_mock.is_(False))
        count_stmt = count_stmt.where(AnalysisResult.is_mock.is_(False))

    offset = max(offset, 0)
    limit = max(limit, 1)
    total = db.scalar(count_stmt) or 0
    items = (
        db.scalars(
            stmt.order_by(AnalysisResult.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        .all()
    )
    return list(items), int(total)


# ---------------------------------------------------------------------------
# AI Summaries
# ---------------------------------------------------------------------------

def create_ai_summary(
    db: Session,
    *,
    summary_id: str,
    analysis_id: str,
    generated_summary: str,
    model_name: str,
    is_mock: bool = False,
) -> AISummary:
    """Persist a generated preliminary AI summary."""
    record = AISummary(
        summary_id=summary_id,
        analysis_id=analysis_id,
        generated_summary=generated_summary,
        model_name=model_name,
        is_mock=is_mock,
    )
    db.add(record)
    _commit_or_rollback(db)
    db.refresh(record)
    return record


def get_ai_summary(db: Session, summary_id: str) -> Optional[AISummary]:
    """Fetch a summary and its evaluations by summary ID."""
    stmt = (
        select(AISummary)
        .options(selectinload(AISummary.evaluations))
        .where(AISummary.summary_id == summary_id)
    )
    return db.scalars(stmt).first()


def get_latest_summary_for_analysis(
    db: Session, analysis_id: str
) -> Optional[AISummary]:
    """Return the most recently created summary for an analysis."""
    stmt = (
        select(AISummary)
        .where(AISummary.analysis_id == analysis_id)
        .order_by(AISummary.created_at.desc())
        .limit(1)
    )
    return db.scalars(stmt).first()


# ---------------------------------------------------------------------------
# Summary Evaluations
# ---------------------------------------------------------------------------

def create_summary_evaluation(
    db: Session,
    *,
    evaluation_id: str,
    summary_id: str,
    accuracy_score: int,
    completeness_score: int,
    no_invented_findings_score: int,
    clarity_score: int,
    cautious_wording_score: int,
    total_score: int,
    evaluation_details: Dict[str, Any],
    is_mock: bool = False,
) -> SummaryEvaluation:
    """Persist an LLM-as-Judge summary evaluation."""
    record = SummaryEvaluation(
        evaluation_id=evaluation_id,
        summary_id=summary_id,
        accuracy_score=accuracy_score,
        completeness_score=completeness_score,
        no_invented_findings_score=no_invented_findings_score,
        clarity_score=clarity_score,
        cautious_wording_score=cautious_wording_score,
        total_score=total_score,
        evaluation_details=evaluation_details,
        is_mock=is_mock,
    )
    db.add(record)
    _commit_or_rollback(db)
    db.refresh(record)
    return record


def list_summary_evaluations(
    db: Session, include_mock: bool = False
) -> List[SummaryEvaluation]:
    """Return summary evaluation records, separating mock vs. real records."""
    stmt = select(SummaryEvaluation)
    if not include_mock:
        stmt = stmt.where(SummaryEvaluation.is_mock.is_(False))
    return list(
        db.scalars(stmt.order_by(SummaryEvaluation.created_at.desc())).all()
    )


def get_average_summary_scores(
    db: Session, include_mock: bool = False
) -> Dict[str, Any]:
    """Aggregate average rubric scores across stored summary evaluations."""
    stmt = select(
        func.count(SummaryEvaluation.evaluation_id),
        func.avg(SummaryEvaluation.accuracy_score),
        func.avg(SummaryEvaluation.completeness_score),
        func.avg(SummaryEvaluation.no_invented_findings_score),
        func.avg(SummaryEvaluation.clarity_score),
        func.avg(SummaryEvaluation.cautious_wording_score),
        func.avg(SummaryEvaluation.total_score),
    )
    if not include_mock:
        stmt = stmt.where(SummaryEvaluation.is_mock.is_(False))

    row = db.execute(stmt).one()
    count = int(row[0] or 0)
    if count == 0:
        return {
            "count": 0,
            "accuracy": None,
            "completeness": None,
            "no_invented_findings": None,
            "clarity": None,
            "cautious_wording": None,
            "total_score": None,
            "max_score": 25,
        }

    return {
        "count": count,
        "accuracy": round(float(row[1]), 2),
        "completeness": round(float(row[2]), 2),
        "no_invented_findings": round(float(row[3]), 2),
        "clarity": round(float(row[4]), 2),
        "cautious_wording": round(float(row[5]), 2),
        "total_score": round(float(row[6]), 2),
        "max_score": 25,
    }


# ---------------------------------------------------------------------------
# Human Reviews
# ---------------------------------------------------------------------------

def create_human_review(
    db: Session,
    *,
    review_id: str,
    analysis_id: str,
    original_summary: Optional[str],
    corrected_summary: Optional[str],
    reviewer_comments: Optional[str],
    review_status: str,
    reviewer_user_id: Optional[int] = None,
    hospital_id: Optional[int] = None,
) -> HumanReview:
    """Persist a human review action and update the analysis review_status."""
    review = HumanReview(
        review_id=review_id,
        analysis_id=analysis_id,
        reviewer_user_id=reviewer_user_id,
        hospital_id=hospital_id,
        original_summary=original_summary,
        corrected_summary=corrected_summary,
        reviewer_comments=reviewer_comments,
        review_status=review_status,
    )
    analysis = db.get(AnalysisResult, analysis_id)
    if analysis:
        analysis.review_status = review_status

    db.add(review)
    _commit_or_rollback(db)
    db.refresh(review)
    return review


def get_human_review(db: Session, review_id: str) -> Optional[HumanReview]:
    """Fetch a single human review record by ID."""
    return db.get(HumanReview, review_id)


def list_human_reviews(
    db: Session,
    *,
    analysis_id: Optional[str] = None,
    review_status: Optional[str] = None,
    offset: int = 0,
    limit: int = 20,
) -> Tuple[List[HumanReview], int]:
    """List human reviews ordered newest first with optional filters."""
    stmt = select(HumanReview)
    count_stmt = select(func.count()).select_from(HumanReview)

    if analysis_id:
        stmt = stmt.where(HumanReview.analysis_id == analysis_id)
        count_stmt = count_stmt.where(HumanReview.analysis_id == analysis_id)
    if review_status:
        stmt = stmt.where(HumanReview.review_status == review_status)
        count_stmt = count_stmt.where(HumanReview.review_status == review_status)

    offset = max(offset, 0)
    limit = max(limit, 1)
    total = db.scalar(count_stmt) or 0
    items = (
        db.scalars(
            stmt.order_by(HumanReview.reviewed_at.desc())
            .offset(offset)
            .limit(limit)
        )
        .all()
    )
    return list(items), int(total)


# ---------------------------------------------------------------------------
# Dashboard Aggregations
# ---------------------------------------------------------------------------

def get_dashboard_db_aggregates(
    db: Session, include_mock: bool = False
) -> Dict[str, Any]:
    """Compute live dashboard metrics directly from SQLite records."""
    base_filter = []
    if not include_mock:
        base_filter.append(AnalysisResult.is_mock.is_(False))

    total_analyzed = int(
        db.scalar(
            select(func.count()).select_from(AnalysisResult).where(*base_filter)
        )
        or 0
    )
    total_flagged = int(
        db.scalar(
            select(func.count())
            .select_from(AnalysisResult)
            .where(*base_filter, AnalysisResult.flagged.is_(True))
        )
        or 0
    )
    total_unflagged = total_analyzed - total_flagged

    status_rows = db.execute(
        select(AnalysisResult.review_status, func.count())
        .where(*base_filter)
        .group_by(AnalysisResult.review_status)
    ).all()
    status_counts = {str(status): int(cnt) for status, cnt in status_rows}

    pred_rows = db.execute(
        select(AnalysisResult.predicted_class, func.count())
        .where(*base_filter)
        .group_by(AnalysisResult.predicted_class)
    ).all()
    prediction_distribution = {str(cls): int(cnt) for cls, cnt in pred_rows}

    recent_records = list(
        db.scalars(
            select(AnalysisResult)
            .where(*base_filter)
            .order_by(AnalysisResult.created_at.desc())
            .limit(10)
        ).all()
    )

    return {
        "total_analyzed_images": total_analyzed,
        "total_flagged_images": total_flagged,
        "total_unflagged_images": total_unflagged,
        "pending_reviews": status_counts.get("pending", 0),
        "accepted_reviews": status_counts.get("accepted", 0),
        "rejected_reviews": status_counts.get("rejected", 0),
        "corrected_reviews": status_counts.get("corrected", 0),
        "prediction_distribution": prediction_distribution,
        "recent_analyses": recent_records,
    }
