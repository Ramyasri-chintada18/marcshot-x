"""Examination pipeline routes (/api/v1/examinations/{id}/...).

Strictly protected by verified doctor authentication, hospital isolation,
and audit logging. Super Admin does not receive automatic access to private
clinical reports.
"""

from __future__ import annotations

import uuid
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import HEATMAP_DISCLAIMER, SUMMARY_DISCLAIMER
from backend.database.connection import get_db
from backend.database.models import (
    AISummary,
    AnalysisResult,
    Hospital,
    HumanReview,
    PublishedReport,
    SummaryEvaluation,
    utcnow,
)
from backend.routes import get_gradcam_service, get_model_service
from backend.services.examination_service import ExaminationService
from backend.services.gradcam_service import GradCAMService
from backend.services.model_service import ModelService
from backend.utils.exceptions import InvalidInputError, ResourceNotFoundError
from backend.utils.permissions import (
    AuthContext,
    record_audit_log,
    require_verified_doctor,
    verify_analysis_access_for_doctor,
)

router = APIRouter(prefix="/examinations", tags=["Examinations Pipeline"])


def _get_exam_service() -> ExaminationService:
    return ExaminationService()


def _load_authorized_exam(db: Session, auth: AuthContext, exam_id: str) -> AnalysisResult:
    rec = db.get(AnalysisResult, exam_id)
    if not rec:
        raise ResourceNotFoundError(f"Examination '{exam_id}' was not found.")
    verify_analysis_access_for_doctor(db, auth, rec)
    return rec


def _serialize_summary(s: AISummary) -> dict:
    return {
        "summary_id": s.summary_id,
        "analysis_id": s.analysis_id,
        "generated_summary": s.generated_summary,
        "provider": s.provider or ("mock" if s.is_mock else "groq"),
        "model_name": s.model_name,
        "summary_version": s.summary_version,
        "output_source": s.output_source or ("MOCK" if s.is_mock else "REAL_LLM"),
        "generation_status": s.generation_status,
        "processing_duration_ms": s.processing_duration_ms,
        "request_ref": s.request_ref,
        "error_message": s.error_message,
        "is_mock": bool(s.is_mock),
        "created_at": s.created_at.isoformat() if s.created_at else None,
        "disclaimer": SUMMARY_DISCLAIMER,
    }


def _serialize_evaluation(e: SummaryEvaluation) -> dict:
    details = dict(e.evaluation_details or {})
    return {
        "evaluation_id": e.evaluation_id,
        "summary_id": e.summary_id,
        "judge_provider": e.judge_provider or details.get("judge_provider") or ("mock" if e.is_mock else "groq"),
        "judge_model": e.judge_model or details.get("evaluator") or "unknown",
        "accuracy": e.accuracy_score,
        "completeness": e.completeness_score,
        "no_invented_findings": e.no_invented_findings_score,
        "clarity": e.clarity_score,
        "cautious_wording": e.cautious_wording_score,
        "total_score": e.total_score,
        "max_score": 25,
        "evaluation_explanation": e.evaluation_explanation or details.get("evaluation_explanation", ""),
        "factual_errors": e.factual_errors or details.get("factual_errors", []),
        "hallucination_warnings": e.hallucination_warnings or details.get("unsupported_claims", []),
        "factual_checks": details.get("factual_checks", {}),
        "quality_gate_status": e.quality_gate_status or details.get("quality_gate_status", "REVISION_REQUIRED"),
        "manual_review_required": True,
        "is_mock": bool(e.is_mock),
        "created_at": e.created_at.isoformat() if e.created_at else None,
    }


class ReviseSummaryRequest(BaseModel):
    feedback: Optional[List[str]] = Field(default=None)


class ExamReviewRequest(BaseModel):
    decision: Literal["draft", "reject_summary", "request_revision", "approved"]
    observations: Optional[str] = Field(default=None, max_length=4000)
    reviewed_findings: Optional[str] = Field(default=None, max_length=4000)
    impression: Optional[str] = Field(default=None, max_length=2000)
    recommendations: Optional[str] = Field(default=None, max_length=2000)
    follow_up_instructions: Optional[str] = Field(default=None, max_length=2000)


class PublishReportRequest(BaseModel):
    reviewed_findings: str = Field(..., min_length=5, max_length=5000)
    impression: str = Field(..., min_length=3, max_length=2500)
    recommendations: Optional[str] = Field(default="", max_length=2500)
    follow_up_instructions: Optional[str] = Field(default="", max_length=2500)
    observations: Optional[str] = Field(default="", max_length=4000)


@router.get("/{exam_id}")
def get_examination_detail(
    exam_id: str,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    """Return full 4-section doctor workspace data for an authorized examination."""
    rec = _load_authorized_exam(db, auth, exam_id)
    summaries = db.scalars(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id)
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    ).all()
    latest_summary = summaries[0] if summaries else None
    latest_eval = (
        db.scalar(
            select(SummaryEvaluation)
            .where(SummaryEvaluation.summary_id == latest_summary.summary_id)
            .order_by(SummaryEvaluation.created_at.desc())
        )
        if latest_summary
        else None
    )
    reviews = db.scalars(
        select(HumanReview)
        .where(HumanReview.analysis_id == rec.analysis_id)
        .order_by(HumanReview.reviewed_at.desc())
    ).all()
    published = db.scalar(
        select(PublishedReport)
        .where(PublishedReport.analysis_id == rec.analysis_id, PublishedReport.is_active.is_(True))
        .order_by(PublishedReport.report_version.desc())
    )
    hosp = db.get(Hospital, rec.hospital_id) if rec.hospital_id else None
    return {
        "examination": {
            "analysis_id": rec.analysis_id,
            "image_id": rec.image_id,
            "hospital_id": rec.hospital_id,
            "hospital_name": hosp.hospital_name if hosp else None,
            "predicted_class": rec.predicted_class,
            "prediction_score": rec.prediction_score,
            "tumor_score": rec.tumor_score,
            "flagged": bool(rec.flagged),
            "class_scores": rec.class_scores,
            "model_version": rec.model_version,
            "heatmap_url": f"/api/v1/heatmaps/{rec.analysis_id}" if rec.heatmap_path else None,
            "heatmap_disclaimer": HEATMAP_DISCLAIMER,
            "image_url": f"/api/v1/images/{rec.image_id}/file",
            "is_mock": bool(rec.is_mock),
            "review_status": rec.review_status,
            "workflow_status": rec.workflow_status,
            "re_review_required": bool(rec.re_review_required),
            "last_error": rec.last_error,
            "created_at": rec.created_at.isoformat() if rec.created_at else None,
        },
        "summary": _serialize_summary(latest_summary) if latest_summary else None,
        "summary_history": [_serialize_summary(s) for s in summaries],
        "evaluation": _serialize_evaluation(latest_eval) if latest_eval else None,
        "reviews": [
            {
                "review_id": r.review_id,
                "review_status": r.review_status,
                "observations": r.observations,
                "corrected_summary": r.corrected_summary,
                "impression": r.impression,
                "recommendations": r.recommendations,
                "follow_up_instructions": r.follow_up_instructions,
                "reviewer_comments": r.reviewer_comments,
                "approved_at": r.approved_at.isoformat() if r.approved_at else None,
                "reviewed_at": r.reviewed_at.isoformat() if r.reviewed_at else None,
            }
            for r in reviews
        ],
        "published_report": (
            {
                "report_id": published.report_id,
                "report_version": published.report_version,
                "report_source": published.report_source,
                "approved_report_content": published.approved_report_content,
                "published_at": published.published_at.isoformat(),
            }
            if published
            else None
        ),
    }


@router.post("/{exam_id}/analyze")
def analyze_examination(
    exam_id: str,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
    model_service: ModelService = Depends(get_model_service),
    gradcam_service: GradCAMService = Depends(get_gradcam_service),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    svc = _get_exam_service()
    res = svc.run_full_analysis(db, rec, model_service, gradcam_service)
    record_audit_log(
        db,
        action="examination_analyzed",
        resource_type="analysis_result",
        resource_id=rec.analysis_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        details={"workflow_status": rec.workflow_status, "is_mock": rec.is_mock},
    )
    return {
        "analysis_id": rec.analysis_id,
        "workflow_status": rec.workflow_status,
        "summary": _serialize_summary(res["summary"]) if res["summary"] else None,
        "evaluation": _serialize_evaluation(res["evaluation"]) if res["evaluation"] else None,
        "warning": res["warning"],
    }


@router.post("/{exam_id}/generate-summary")
def generate_exam_summary(
    exam_id: str,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    summary = _get_exam_service().generate_summary_for_exam(db, rec)
    record_audit_log(
        db,
        action="examination_summary_generated",
        resource_type="ai_summary",
        resource_id=summary.summary_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        details={"model_name": summary.model_name, "version": summary.summary_version},
    )
    return {"summary": _serialize_summary(summary), "workflow_status": rec.workflow_status}


@router.post("/{exam_id}/evaluate-summary")
def evaluate_exam_summary(
    exam_id: str,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    latest_summary = db.scalar(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id, AISummary.generation_status == "completed")
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    )
    if not latest_summary:
        raise ResourceNotFoundError("No completed summary exists to evaluate.")
    eval_rec = _get_exam_service().evaluate_summary_for_exam(db, rec, latest_summary)
    record_audit_log(
        db,
        action="examination_summary_evaluated",
        resource_type="summary_evaluation",
        resource_id=eval_rec.evaluation_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        details={"judge_model": eval_rec.judge_model, "total_score": eval_rec.total_score},
    )
    return {"evaluation": _serialize_evaluation(eval_rec), "workflow_status": rec.workflow_status}


@router.post("/{exam_id}/revise-summary")
def revise_exam_summary(
    exam_id: str,
    payload: ReviseSummaryRequest,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    res = _get_exam_service().revise_summary_if_needed(
        db, rec, explicit_feedback=payload.feedback
    )
    return {
        "summary": _serialize_summary(res["summary"]),
        "evaluation": _serialize_evaluation(res["evaluation"]),
        "revisions_done": res["revisions_done"],
        "warning": res["warning"],
        "workflow_status": rec.workflow_status,
    }


@router.get("/{exam_id}/summary")
def get_exam_summary(
    exam_id: str,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    summaries = db.scalars(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id)
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    ).all()
    if not summaries:
        raise ResourceNotFoundError("No summary found for this examination.")
    return {
        "summary": _serialize_summary(summaries[0]),
        "history": [_serialize_summary(s) for s in summaries],
    }


@router.get("/{exam_id}/evaluation")
def get_exam_evaluation(
    exam_id: str,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    latest_summary = db.scalar(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id)
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    )
    if not latest_summary:
        raise ResourceNotFoundError("No summary found for this examination.")
    ev = db.scalar(
        select(SummaryEvaluation)
        .where(SummaryEvaluation.summary_id == latest_summary.summary_id)
        .order_by(SummaryEvaluation.created_at.desc())
    )
    if not ev:
        raise ResourceNotFoundError("No LLM judge evaluation found for the latest summary.")
    return {"evaluation": _serialize_evaluation(ev)}


@router.post("/{exam_id}/review", status_code=status.HTTP_201_CREATED)
def submit_exam_review(
    exam_id: str,
    payload: ExamReviewRequest,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    rec = _load_authorized_exam(db, auth, exam_id)
    latest_summary = db.scalar(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id)
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    )
    latest_eval = (
        db.scalar(
            select(SummaryEvaluation)
            .where(SummaryEvaluation.summary_id == latest_summary.summary_id)
            .order_by(SummaryEvaluation.created_at.desc())
        )
        if latest_summary
        else None
    )

    status_map = {
        "draft": "pending",
        "reject_summary": "rejected",
        "request_revision": "pending",
        "approved": "accepted",
    }
    wf_map = {
        "draft": "AWAITING_RADIOLOGIST_REVIEW",
        "reject_summary": "REVISION_REQUIRED",
        "request_revision": "REVISION_REQUIRED",
        "approved": "DOCTOR_APPROVED",
    }
    if payload.decision == "approved" and (rec.is_mock or rec.re_review_required):
        raise InvalidInputError(
            "Mock AI examinations cannot be approved as verified clinical reports. "
            "Re-run analysis with a trained model and real LLM pipeline first."
        )

    review = HumanReview(
        review_id=f"REV_{uuid.uuid4().hex[:12].upper()}",
        analysis_id=rec.analysis_id,
        reviewer_user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        summary_id=latest_summary.summary_id if latest_summary else None,
        evaluation_id=latest_eval.evaluation_id if latest_eval else None,
        original_summary=latest_summary.generated_summary if latest_summary else None,
        corrected_summary=payload.reviewed_findings,
        reviewer_comments=payload.recommendations,
        observations=payload.observations,
        impression=payload.impression,
        recommendations=payload.recommendations,
        follow_up_instructions=payload.follow_up_instructions,
        review_status=status_map[payload.decision],
        approved_at=utcnow() if payload.decision == "approved" else None,
    )
    rec.review_status = status_map[payload.decision]
    rec.workflow_status = wf_map[payload.decision]
    db.add(review)
    db.commit()
    db.refresh(review)

    record_audit_log(
        db,
        action=f"examination_review_{payload.decision}",
        resource_type="human_review",
        resource_id=review.review_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        details={"analysis_id": rec.analysis_id},
    )
    return {
        "review_id": review.review_id,
        "review_status": review.review_status,
        "workflow_status": rec.workflow_status,
    }


@router.post("/{exam_id}/approve")
def approve_examination_report(
    exam_id: str,
    payload: PublishReportRequest,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    """Explicitly approve a radiologist-reviewed real-model examination."""
    rec = _load_authorized_exam(db, auth, exam_id)
    if rec.is_mock or rec.re_review_required:
        raise InvalidInputError(
            "Cannot approve a report backed by mock AI output. Re-run with trained weights first."
        )
    latest_summary = db.scalar(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id)
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    )
    latest_eval = (
        db.scalar(
            select(SummaryEvaluation)
            .where(SummaryEvaluation.summary_id == latest_summary.summary_id)
            .order_by(SummaryEvaluation.created_at.desc())
        )
        if latest_summary
        else None
    )
    review = HumanReview(
        review_id=f"REV_{uuid.uuid4().hex[:12].upper()}",
        analysis_id=rec.analysis_id,
        reviewer_user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        summary_id=latest_summary.summary_id if latest_summary else None,
        evaluation_id=latest_eval.evaluation_id if latest_eval else None,
        original_summary=latest_summary.generated_summary if latest_summary else None,
        corrected_summary=payload.reviewed_findings.strip(),
        reviewer_comments=(payload.recommendations or "").strip(),
        observations=(payload.observations or "").strip(),
        impression=payload.impression.strip(),
        recommendations=(payload.recommendations or "").strip(),
        follow_up_instructions=(payload.follow_up_instructions or "").strip(),
        review_status="accepted",
        approved_at=utcnow(),
    )
    rec.review_status = "accepted"
    rec.workflow_status = "DOCTOR_APPROVED"
    rec.doctor_id = auth.doctor.id if auth.doctor else None
    db.add(review)
    db.commit()
    db.refresh(review)

    record_audit_log(
        db,
        action="examination_approved",
        resource_type="human_review",
        resource_id=review.review_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        details={"analysis_id": rec.analysis_id},
    )
    return {
        "message": "Examination approved by radiologist.",
        "review_id": review.review_id,
        "workflow_status": rec.workflow_status,
    }


@router.post("/{exam_id}/publish", status_code=status.HTTP_201_CREATED)
def publish_examination_report(
    exam_id: str,
    payload: PublishReportRequest,
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    """Publish the final radiologist-approved report separately from raw AI drafts."""
    rec = _load_authorized_exam(db, auth, exam_id)
    if rec.is_mock or rec.re_review_required:
        raise InvalidInputError(
            "Mock AI reports cannot be published to patients as verified reports. "
            "Re-run real inference, Groq summary, LLM judge, and fresh radiologist review first."
        )

    latest_summary = db.scalar(
        select(AISummary)
        .where(AISummary.analysis_id == rec.analysis_id, AISummary.is_mock.is_(False))
        .order_by(AISummary.summary_version.desc(), AISummary.created_at.desc())
    )
    latest_eval = (
        db.scalar(
            select(SummaryEvaluation)
            .where(SummaryEvaluation.summary_id == latest_summary.summary_id, SummaryEvaluation.is_mock.is_(False))
            .order_by(SummaryEvaluation.created_at.desc())
        )
        if latest_summary
        else None
    )

    # Deactivate prior published versions for clean provenance
    for prev in db.scalars(
        select(PublishedReport).where(
            PublishedReport.analysis_id == rec.analysis_id,
            PublishedReport.is_active.is_(True),
        )
    ).all():
        prev.is_active = False

    prev_count = (
        db.scalar(
            select(func.count())
            .select_from(PublishedReport)
            .where(PublishedReport.analysis_id == rec.analysis_id)
        )
        or 0
    )
    hosp = db.get(Hospital, rec.hospital_id) if rec.hospital_id else None
    report_id = f"RPT_{uuid.uuid4().hex[:12].upper()}"
    now = utcnow()
    content = {
        "report_id": report_id,
        "hospital_name": hosp.hospital_name if hosp else "Research Demo Hospital",
        "radiologist_name": auth.user.full_name,
        "exam_date": rec.created_at.date().isoformat() if rec.created_at else now.date().isoformat(),
        "approval_date": now.date().isoformat(),
        "reviewed_findings": payload.reviewed_findings.strip(),
        "impression": payload.impression.strip(),
        "recommendations": (payload.recommendations or "").strip(),
        "follow_up_instructions": (payload.follow_up_instructions or "").strip(),
        "disclaimer": SUMMARY_DISCLAIMER,
    }
    provenance = {
        "model_version": rec.model_version,
        "generator_model": latest_summary.model_name if latest_summary else None,
        "judge_model": latest_eval.judge_model if latest_eval else None,
        "judge_total_score": latest_eval.total_score if latest_eval else None,
        "quality_gate_status": latest_eval.quality_gate_status if latest_eval else None,
        "approved_by_user_id": auth.user.id,
        "is_mock": False,
    }

    pub = PublishedReport(
        report_id=report_id,
        analysis_id=rec.analysis_id,
        patient_id=rec.patient_id,
        hospital_id=rec.hospital_id,
        approving_doctor_id=auth.doctor.id if auth.doctor else None,
        approved_report_content=content,
        report_version=int(prev_count) + 1,
        report_source="RADIOLOGIST_APPROVED_REAL_MODEL",
        provenance=provenance,
        is_active=True,
        published_at=now,
    )
    rec.review_status = "accepted"
    rec.workflow_status = "REPORT_PUBLISHED"
    rec.doctor_id = auth.doctor.id if auth.doctor else None
    db.add(pub)
    db.commit()
    db.refresh(pub)

    record_audit_log(
        db,
        action="examination_report_published",
        resource_type="published_report",
        resource_id=pub.report_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
        details={"analysis_id": rec.analysis_id, "report_version": pub.report_version},
    )
    return {
        "message": "Approved report published to Patient Dashboard.",
        "report_id": pub.report_id,
        "report_version": pub.report_version,
        "workflow_status": rec.workflow_status,
        "published_report": content,
    }
