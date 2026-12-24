"""Super Admin management, verification, aggregate metrics, and audit log routes.

Note: Super Admin does NOT automatically receive access to private patient MRI
images or clinical reports.
"""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.database.models import (
    AISummary,
    AnalysisResult,
    AuditLog,
    Doctor,
    DoctorHospital,
    Hospital,
    Patient,
    PublishedReport,
    SummaryEvaluation,
    User,
)
from backend.routes import get_evaluation_service
from backend.services.evaluation_service import EvaluationService
from backend.services.examination_service import ExaminationService
from backend.services.hospital_service import (
    get_doctor_affiliations,
    get_hospital_by_id,
    serialize_hospital,
)
from backend.services.user_service import serialize_user_safe
from backend.utils.exceptions import InvalidInputError, ResourceNotFoundError
from backend.utils.permissions import (
    AuthContext,
    record_audit_log,
    require_super_admin,
)

router = APIRouter(prefix="/admin", tags=["Super Admin"])


class VerifyDoctorRequest(BaseModel):
    verification_status: Literal["verified", "rejected", "pending"]
    approve_affiliations: bool = True
    hospital_id: Optional[int] = None


class ApproveHospitalRequest(BaseModel):
    verification_status: Literal["verified", "rejected", "pending"]
    is_active: bool = True


class UpdateUserStatusRequest(BaseModel):
    is_active: bool


@router.get("/users")
def admin_list_users(
    role: Optional[str] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
    _admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    stmt = select(User)
    if role:
        stmt = stmt.where(User.role == role.lower())
    if is_active is not None:
        stmt = stmt.where(User.is_active.is_(is_active))
    users = db.scalars(stmt.order_by(User.created_at.desc())).all()
    return {
        "items": [serialize_user_safe(u, db=db) for u in users],
        "total": len(users),
    }


@router.get("/doctors")
def admin_list_doctors(
    verification_status: Optional[str] = Query(default=None),
    _admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    stmt = select(Doctor)
    if verification_status:
        stmt = stmt.where(Doctor.verification_status == verification_status.lower())
    doctors = db.scalars(stmt.order_by(Doctor.id.desc())).all()
    items = []
    for doc in doctors:
        user = db.get(User, doc.user_id)
        if not user:
            continue
        items.append(
            serialize_user_safe(
                user,
                doctor=doc,
                affiliations=get_doctor_affiliations(db, doc),
                db=db,
            )
        )
    return {"items": items, "total": len(items)}


@router.get("/patients")
def admin_list_patients(
    _admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    patients = db.scalars(select(Patient).order_by(Patient.id.desc())).all()
    items = []
    for pat in patients:
        user = db.get(User, pat.user_id)
        if not user:
            continue
        items.append(serialize_user_safe(user, patient=pat, db=db))
    return {"items": items, "total": len(items)}


@router.get("/hospitals")
def admin_list_hospitals(
    verification_status: Optional[str] = Query(default=None),
    _admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    stmt = select(Hospital)
    if verification_status:
        stmt = stmt.where(Hospital.verification_status == verification_status.lower())
    hospitals = db.scalars(stmt.order_by(Hospital.created_at.desc())).all()
    return {
        "items": [serialize_hospital(h) for h in hospitals],
        "total": len(hospitals),
    }


@router.patch("/doctors/{doctor_id}/verify")
def admin_verify_doctor(
    doctor_id: int,
    payload: VerifyDoctorRequest,
    admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    """Verify or reject a doctor account and optionally approve hospital affiliations."""
    doctor = db.get(Doctor, doctor_id)
    if not doctor:
        raise ResourceNotFoundError(f"Doctor #{doctor_id} was not found.")
    user = db.get(User, doctor.user_id)
    if not user:
        raise ResourceNotFoundError("Associated user record not found.")

    doctor.verification_status = payload.verification_status
    user.verification_status = payload.verification_status

    if payload.approve_affiliations and payload.verification_status == "verified":
        aff_stmt = select(DoctorHospital).where(DoctorHospital.doctor_id == doctor.id)
        if payload.hospital_id is not None:
            aff_stmt = aff_stmt.where(DoctorHospital.hospital_id == payload.hospital_id)
        for aff in db.scalars(aff_stmt).all():
            hosp = db.get(Hospital, aff.hospital_id)
            if hosp and hosp.verification_status == "verified" and hosp.is_active:
                aff.affiliation_status = "approved"
    elif payload.verification_status == "rejected":
        for aff in db.scalars(
            select(DoctorHospital).where(
                DoctorHospital.doctor_id == doctor.id,
                DoctorHospital.affiliation_status == "pending",
            )
        ).all():
            aff.affiliation_status = "rejected"

    db.commit()
    db.refresh(doctor)
    db.refresh(user)

    record_audit_log(
        db,
        action=f"admin_doctor_{payload.verification_status}",
        resource_type="doctor",
        resource_id=doctor.doctor_id,
        user_id=admin.user.id,
        hospital_id=payload.hospital_id,
        details={"approve_affiliations": payload.approve_affiliations},
    )
    return {
        "message": f"Doctor {doctor.doctor_id} marked as {payload.verification_status}.",
        "doctor": serialize_user_safe(
            user,
            doctor=doctor,
            affiliations=get_doctor_affiliations(db, doctor),
            db=db,
        ),
    }


@router.patch("/hospitals/{hospital_id}/approve")
def admin_approve_hospital(
    hospital_id: int,
    payload: ApproveHospitalRequest,
    admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    """Approve, reject, or toggle active status for a hospital."""
    hospital = get_hospital_by_id(db, hospital_id)
    hospital.verification_status = payload.verification_status
    hospital.is_active = payload.is_active
    db.commit()
    db.refresh(hospital)

    record_audit_log(
        db,
        action=f"admin_hospital_{payload.verification_status}",
        resource_type="hospital",
        resource_id=hospital.hospital_code,
        user_id=admin.user.id,
        hospital_id=hospital.id,
        details={"is_active": payload.is_active},
    )
    return {
        "message": f"Hospital '{hospital.hospital_name}' updated to {payload.verification_status}.",
        "hospital": serialize_hospital(hospital),
    }


@router.patch("/users/{user_id}/status")
def admin_update_user_status(
    user_id: int,
    payload: UpdateUserStatusRequest,
    admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    """Activate or deactivate a user account (Super Admin cannot deactivate self)."""
    if user_id == admin.user.id and not payload.is_active:
        raise InvalidInputError("You cannot deactivate your own Super Admin account.")
    user = db.get(User, user_id)
    if not user:
        raise ResourceNotFoundError(f"User #{user_id} was not found.")
    user.is_active = payload.is_active
    db.commit()
    db.refresh(user)

    record_audit_log(
        db,
        action="admin_user_status_changed",
        resource_type="user",
        resource_id=str(user.id),
        user_id=admin.user.id,
        details={"is_active": payload.is_active, "target_role": user.role},
    )
    return {
        "message": f"User account {'activated' if user.is_active else 'deactivated'}.",
        "user": serialize_user_safe(user, db=db),
    }


@router.get("/statistics")
def admin_statistics(
    request: Request,
    _admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
):
    """Return aggregate platform metrics and live service statuses (no private patient MRI images or reports)."""
    total_hospitals = db.scalar(select(func.count()).select_from(Hospital)) or 0
    pending_hospitals = (
        db.scalar(
            select(func.count())
            .select_from(Hospital)
            .where(Hospital.verification_status == "pending")
        )
        or 0
    )
    total_doctors = db.scalar(select(func.count()).select_from(Doctor)) or 0
    pending_doctors = (
        db.scalar(
            select(func.count())
            .select_from(Doctor)
            .where(Doctor.verification_status == "pending")
        )
        or 0
    )
    total_patients = db.scalar(select(func.count()).select_from(Patient)) or 0
    active_users = (
        db.scalar(
            select(func.count()).select_from(User).where(User.is_active.is_(True))
        )
        or 0
    )
    inactive_users = (
        db.scalar(
            select(func.count()).select_from(User).where(User.is_active.is_(False))
        )
        or 0
    )
    total_analyses = db.scalar(select(func.count()).select_from(AnalysisResult)) or 0
    real_predictions = (
        db.scalar(
            select(func.count()).select_from(AnalysisResult).where(AnalysisResult.is_mock.is_(False))
        )
        or 0
    )
    mock_re_review = (
        db.scalar(
            select(func.count()).select_from(AnalysisResult).where(AnalysisResult.re_review_required.is_(True))
        )
        or 0
    )
    real_llm_summaries = (
        db.scalar(
            select(func.count())
            .select_from(AISummary)
            .where(AISummary.output_source == "REAL_LLM", AISummary.generation_status == "completed")
        )
        or 0
    )
    failed_llm_requests = (
        db.scalar(
            select(func.count())
            .select_from(AISummary)
            .where(AISummary.generation_status == "failed")
        )
        or 0
    )
    evaluated_summaries = (
        db.scalar(
            select(func.count())
            .select_from(SummaryEvaluation)
            .where(SummaryEvaluation.is_mock.is_(False))
        )
        or 0
    )
    summaries_needing_revision = (
        db.scalar(
            select(func.count())
            .select_from(SummaryEvaluation)
            .where(SummaryEvaluation.quality_gate_status.in_(["REVISION_REQUIRED", "REJECTED"]))
        )
        or 0
    )
    pending_radiologist_reviews = (
        db.scalar(
            select(func.count())
            .select_from(AnalysisResult)
            .where(AnalysisResult.review_status.in_(["pending", "re_review_required"]))
        )
        or 0
    )
    published_reports = (
        db.scalar(
            select(func.count())
            .select_from(PublishedReport)
            .where(PublishedReport.is_active.is_(True))
        )
        or 0
    )
    model_eval = evaluation_service.get_model_evaluation()
    service_status = ExaminationService(settings=request.app.state.settings).get_pipeline_service_status(
        request.app.state.model_service,
        request.app.state.gradcam_service,
    )

    return {
        "total_hospitals": int(total_hospitals),
        "pending_hospital_requests": int(pending_hospitals),
        "total_doctors": int(total_doctors),
        "pending_doctor_verifications": int(pending_doctors),
        "total_patients": int(total_patients),
        "active_users": int(active_users),
        "inactive_users": int(inactive_users),
        "total_analyses": int(total_analyses),
        "pipeline_statistics": {
            "real_model_predictions": int(real_predictions),
            "real_llm_summaries": int(real_llm_summaries),
            "evaluated_summaries": int(evaluated_summaries),
            "summaries_requiring_revision": int(summaries_needing_revision),
            "failed_llm_requests": int(failed_llm_requests),
            "pending_radiologist_reviews": int(pending_radiologist_reviews),
            "published_reports": int(published_reports),
            "mock_reports_flagged_re_review": int(mock_re_review),
        },
        "service_status": service_status,
        "aggregate_ai_metrics": {
            "available": bool(model_eval.get("available")),
            "classification_metrics": model_eval.get("classification_metrics"),
            "flagging_metrics": model_eval.get("flagging_metrics"),
            "evaluated_images": model_eval.get("evaluated_images"),
        },
    }


@router.get("/audit-logs")
def admin_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    action: Optional[str] = Query(default=None),
    _admin: AuthContext = Depends(require_super_admin),
    db: Session = Depends(get_db),
):
    stmt = select(AuditLog)
    if action:
        stmt = stmt.where(AuditLog.action == action)
    logs = db.scalars(stmt.order_by(AuditLog.timestamp.desc()).limit(limit)).all()
    items = []
    for entry in logs:
        user = db.get(User, entry.user_id) if entry.user_id else None
        items.append(
            {
                "id": entry.id,
                "user_id": entry.user_id,
                "user_email": user.email if user else None,
                "user_role": user.role if user else None,
                "hospital_id": entry.hospital_id,
                "action": entry.action,
                "resource_type": entry.resource_type,
                "resource_id": entry.resource_id,
                "details": entry.details,
                "timestamp": entry.timestamp.isoformat() if entry.timestamp else None,
            }
        )
    return {"items": items, "total": len(items)}
