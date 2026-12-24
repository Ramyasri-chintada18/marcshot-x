"""Patient profile, approved reports, hospital access, and consent management routes."""

from __future__ import annotations

import io
import json
import mimetypes
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import HEATMAP_DISCLAIMER, PROJECT_ROOT, SUMMARY_DISCLAIMER
from backend.database.connection import get_db
from backend.database.models import (
    AISummary,
    AnalysisResult,
    Doctor,
    Hospital,
    MRIImage,
    PatientConsent,
    PatientUpload,
    PublishedReport,
)
from backend.routes import get_gradcam_service, get_model_service, get_summary_service
from backend.services.gradcam_service import GradCAMService
from backend.services.model_service import ModelService
from backend.services.summary_service import SummaryService
from backend.services.hospital_service import get_hospital_by_id, list_hospitals, serialize_hospital
from backend.services.user_service import serialize_user_safe
from backend.utils.exceptions import AuthorizationError, InvalidInputError, ResourceNotFoundError
from backend.utils.permissions import AuthContext, record_audit_log, require_patient
from backend.utils.security import ensure_utc, utcnow, validate_phone

router = APIRouter(prefix="/patients", tags=["Patients"])


class PatientProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=180)
    phone: Optional[str] = Field(default=None, min_length=7, max_length=32)
    city: Optional[str] = Field(default=None, min_length=2, max_length=100)
    state: Optional[str] = Field(default=None, min_length=2, max_length=100)
    gender: Optional[str] = Field(default=None, max_length=32)
    preferred_hospital_id: Optional[int] = Field(default=None)


class CreateConsentRequest(BaseModel):
    hospital_id: int
    doctor_id: Optional[int] = Field(default=None)
    expires_in_days: Optional[int] = Field(default=90, ge=1, le=365)


@router.get("/me")
def get_patient_profile(
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Return authenticated patient profile and unique NA-PAT ID."""
    return {
        "user": serialize_user_safe(
            auth.user,
            patient=auth.patient,
            active_hospital_id=auth.active_hospital_id,
            db=db,
        )
    }


@router.put("/me")
def update_patient_profile(
    payload: PatientProfileUpdateRequest,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Update editable fields on the authenticated patient's profile."""
    patient = auth.patient
    assert patient is not None

    if payload.full_name is not None:
        auth.user.full_name = payload.full_name.strip()
    if payload.phone is not None:
        auth.user.phone = validate_phone(payload.phone)
    if payload.city is not None:
        patient.city = payload.city.strip()
    if payload.state is not None:
        patient.state = payload.state.strip()
    if payload.gender is not None:
        patient.gender = payload.gender.strip() or None
    if payload.preferred_hospital_id is not None:
        hosp = get_hospital_by_id(db, payload.preferred_hospital_id)
        if hosp.verification_status != "verified" or not hosp.is_active:
            raise InvalidInputError("Selected preferred hospital is not available.")
        patient.preferred_hospital_id = hosp.id

    db.commit()
    db.refresh(auth.user)
    db.refresh(patient)
    record_audit_log(
        db,
        action="patient_profile_updated",
        resource_type="patient",
        resource_id=patient.patient_id,
        user_id=auth.user.id,
    )
    return {
        "message": "Patient profile updated.",
        "user": serialize_user_safe(
            auth.user,
            patient=patient,
            active_hospital_id=auth.active_hospital_id,
            db=db,
        ),
    }


@router.get("/hospitals")
def list_patient_hospitals(
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """List verified participating hospitals plus the patient's associated hospitals."""
    assert auth.patient is not None
    all_verified = list_hospitals(db, verified_only=True, active_only=True)

    associated_ids = set()
    if auth.patient.preferred_hospital_id:
        associated_ids.add(auth.patient.preferred_hospital_id)
    associated_ids.update(
        hid
        for hid in db.scalars(
            select(AnalysisResult.hospital_id).where(
                AnalysisResult.patient_id == auth.patient.id,
                AnalysisResult.hospital_id.is_not(None),
            )
        ).all()
        if hid is not None
    )
    associated_ids.update(
        db.scalars(
            select(PatientConsent.hospital_id).where(
                PatientConsent.patient_id == auth.patient.id,
                PatientConsent.consent_status == "active",
                PatientConsent.revoked_at.is_(None),
            )
        ).all()
    )

    items = []
    for hosp in all_verified:
        data = serialize_hospital(hosp)
        data["is_associated"] = hosp.id in associated_ids
        items.append(data)
    return {"items": items, "total": len(items)}


@router.get("/reports")
def list_patient_reports(
    hospital_id: Optional[int] = Query(default=None),
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Return ONLY the authenticated patient's own reports.

    Strict clinical safety guarantee: unapproved AI predictions or summaries
    are NEVER presented as medical diagnoses to patients.
    """
    assert auth.patient is not None
    stmt = select(AnalysisResult).where(AnalysisResult.patient_id == auth.patient.id)
    if hospital_id is not None:
        stmt = stmt.where(AnalysisResult.hospital_id == hospital_id)

    analyses = db.scalars(stmt.order_by(AnalysisResult.created_at.desc())).all()
    items = []
    for rec in analyses:
        hosp = db.get(Hospital, rec.hospital_id) if rec.hospital_id else None
        is_mock_or_rereview = (
            bool(rec.is_mock)
            or bool(rec.re_review_required)
            or rec.review_status == "re_review_required"
            or rec.workflow_status == "RE_REVIEW_REQUIRED"
        )
        published = db.scalar(
            select(PublishedReport)
            .where(
                PublishedReport.analysis_id == rec.analysis_id,
                PublishedReport.is_active.is_(True),
            )
            .order_by(PublishedReport.report_version.desc())
        )
        latest_review = rec.reviews[0] if rec.reviews else None

        if is_mock_or_rereview:
            items.append(
                {
                    "analysis_id": rec.analysis_id,
                    "image_id": rec.image_id,
                    "hospital_id": rec.hospital_id,
                    "hospital_name": hosp.hospital_name if hosp else "Research Demo Hospital",
                    "exam_date": rec.created_at.date().isoformat(),
                    "report_status": "Re-review Required",
                    "workflow_status": "RE_REVIEW_REQUIRED",
                    "is_approved": False,
                    "re_review_required": True,
                    "approved_summary": None,
                    "reviewed_findings": None,
                    "impression": None,
                    "doctor_recommendations": None,
                    "follow_up_info": (
                        "A previous draft relied on prototype mock output and cannot be published "
                        "as a verified real-model report. Fresh radiologist review is required."
                    ),
                    "reviewed_at": None,
                    "disclaimer": SUMMARY_DISCLAIMER,
                }
            )
        elif published is not None:
            content = dict(published.approved_report_content or {})
            items.append(
                {
                    "analysis_id": rec.analysis_id,
                    "report_id": published.report_id,
                    "image_id": rec.image_id,
                    "hospital_id": rec.hospital_id,
                    "hospital_name": content.get("hospital_name") or (hosp.hospital_name if hosp else "Research Demo Hospital"),
                    "radiologist_name": content.get("radiologist_name"),
                    "exam_date": content.get("exam_date") or rec.created_at.date().isoformat(),
                    "approval_date": content.get("approval_date"),
                    "report_status": "Report available",
                    "workflow_status": "REPORT_PUBLISHED",
                    "is_approved": True,
                    "re_review_required": False,
                    "approved_summary": content.get("reviewed_findings") or "",
                    "reviewed_findings": content.get("reviewed_findings") or "",
                    "impression": content.get("impression") or "",
                    "doctor_recommendations": content.get("recommendations") or "",
                    "follow_up_info": content.get("follow_up_instructions") or "Please follow up with your reviewing physician for clinical guidance.",
                    "reviewed_at": published.published_at.isoformat() if published.published_at else None,
                    "disclaimer": SUMMARY_DISCLAIMER,
                }
            )
        elif rec.review_status in ("accepted", "corrected") and not rec.is_mock:
            latest_summary = rec.summaries[0] if rec.summaries else None
            approved_text = (
                (latest_review.corrected_summary if latest_review else None)
                or (latest_summary.generated_summary if latest_summary else None)
                or ""
            )
            items.append(
                {
                    "analysis_id": rec.analysis_id,
                    "image_id": rec.image_id,
                    "hospital_id": rec.hospital_id,
                    "hospital_name": hosp.hospital_name if hosp else "Research Demo Hospital",
                    "exam_date": rec.created_at.date().isoformat(),
                    "report_status": "Report approved",
                    "workflow_status": "DOCTOR_APPROVED",
                    "is_approved": True,
                    "re_review_required": False,
                    "approved_summary": approved_text,
                    "reviewed_findings": approved_text,
                    "ai_summary": latest_summary.generated_summary if latest_summary else None,
                    "impression": (latest_review.impression if latest_review else "") or "",
                    "doctor_recommendations": (latest_review.recommendations or latest_review.reviewer_comments if latest_review else "") or "",
                    "follow_up_info": (latest_review.follow_up_instructions if latest_review else "") or "Please follow up with your reviewing physician for clinical guidance.",
                    "reviewed_at": latest_review.reviewed_at.isoformat() if latest_review else None,
                    "disclaimer": SUMMARY_DISCLAIMER,
                }
            )
        else:
            items.append(
                {
                    "analysis_id": rec.analysis_id,
                    "image_id": rec.image_id,
                    "hospital_id": rec.hospital_id,
                    "hospital_name": hosp.hospital_name if hosp else "Research Demo Hospital",
                    "exam_date": rec.created_at.date().isoformat(),
                    "report_status": "Awaiting radiologist review",
                    "workflow_status": rec.workflow_status or "AWAITING_RADIOLOGIST_REVIEW",
                    "is_approved": False,
                    "re_review_required": False,
                    "approved_summary": None,
                    "reviewed_findings": None,
                    "impression": None,
                    "doctor_recommendations": None,
                    "follow_up_info": (
                        "Your MRI examination is awaiting verification by a certified radiologist. "
                        "Preliminary AI outputs are not released before doctor approval."
                    ),
                    "reviewed_at": None,
                    "disclaimer": SUMMARY_DISCLAIMER,
                }
            )

    record_audit_log(
        db,
        action="patient_viewed_reports",
        resource_type="patient_reports",
        resource_id=auth.patient.patient_id,
        user_id=auth.user.id,
        hospital_id=hospital_id,
    )
    return {"items": items, "total": len(items), "patient_id": auth.patient.patient_id}


@router.get("/reports/{analysis_id}/download")
def download_approved_patient_report(
    analysis_id: str,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Download a doctor-approved report belonging to the authenticated patient."""
    assert auth.patient is not None
    rec = db.get(AnalysisResult, analysis_id)
    if not rec:
        raise ResourceNotFoundError(f"Report '{analysis_id}' was not found.")
    if rec.patient_id != auth.patient.id:
        raise AuthorizationError("You can only download your own approved reports.")
    if rec.is_mock or rec.re_review_required or rec.review_status == "re_review_required":
        raise AuthorizationError(
            "This report relied on prototype mock output and is marked RE_REVIEW_REQUIRED. "
            "It cannot be downloaded as a verified real-model report."
        )
    if rec.review_status not in ("accepted", "corrected"):
        raise AuthorizationError(
            "This report has not yet been approved by a doctor and cannot be downloaded."
        )

    hosp = db.get(Hospital, rec.hospital_id) if rec.hospital_id else None
    published = db.scalar(
        select(PublishedReport)
        .where(PublishedReport.analysis_id == rec.analysis_id, PublishedReport.is_active.is_(True))
        .order_by(PublishedReport.report_version.desc())
    )
    latest_review = rec.reviews[0] if rec.reviews else None
    if published is not None:
        report_payload = {
            "platform": "NeuroAssist AI (Research Prototype)",
            "patient_id": auth.patient.patient_id,
            "patient_name": auth.user.full_name,
            **dict(published.approved_report_content or {}),
            "report_source": published.report_source,
            "status": "Report available",
            "disclaimer": SUMMARY_DISCLAIMER,
        }
    else:
        report_payload = {
            "platform": "NeuroAssist AI (Research Prototype)",
            "patient_id": auth.patient.patient_id,
            "patient_name": auth.user.full_name,
            "report_id": rec.analysis_id,
            "hospital": hosp.hospital_name if hosp else "Research Demo Hospital",
            "exam_date": rec.created_at.date().isoformat(),
            "status": "Doctor Approved",
            "reviewed_findings": (latest_review.corrected_summary if latest_review else "") or "",
            "impression": (latest_review.impression if latest_review else "") or "",
            "doctor_recommendations": (latest_review.recommendations or latest_review.reviewer_comments if latest_review else "") or "",
            "follow_up_instructions": (latest_review.follow_up_instructions if latest_review else "") or "",
            "reviewed_at": latest_review.reviewed_at.isoformat() if latest_review else None,
            "disclaimer": SUMMARY_DISCLAIMER,
        }
    record_audit_log(
        db,
        action="patient_downloaded_report",
        resource_type="analysis_result",
        resource_id=rec.analysis_id,
        user_id=auth.user.id,
        hospital_id=rec.hospital_id,
    )
    content = json.dumps(report_payload, indent=2)
    return Response(
        content=content,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="NeuroAssist_Report_{rec.analysis_id}.json"'
        },
    )


@router.get("/consents")
def list_patient_consents(
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """List consents granted by the authenticated patient."""
    assert auth.patient is not None
    rows = db.scalars(
        select(PatientConsent)
        .where(PatientConsent.patient_id == auth.patient.id)
        .order_by(PatientConsent.granted_at.desc())
    ).all()
    items = []
    for c in rows:
        hosp = db.get(Hospital, c.hospital_id)
        doc = db.get(Doctor, c.doctor_id) if c.doctor_id else None
        status_label = c.consent_status
        if (
            status_label == "active"
            and c.expires_at is not None
            and ensure_utc(c.expires_at) <= utcnow()
        ):
            status_label = "expired"
        items.append(
            {
                "id": c.id,
                "hospital_id": c.hospital_id,
                "hospital_name": hosp.hospital_name if hosp else f"Hospital #{c.hospital_id}",
                "doctor_id": c.doctor_id,
                "doctor_code": doc.doctor_id if doc else None,
                "consent_status": status_label,
                "granted_at": c.granted_at.isoformat() if c.granted_at else None,
                "expires_at": c.expires_at.isoformat() if c.expires_at else None,
                "revoked_at": c.revoked_at.isoformat() if c.revoked_at else None,
            }
        )
    return {"items": items, "total": len(items)}


@router.post("/consents", status_code=status.HTTP_201_CREATED)
def grant_patient_consent(
    payload: CreateConsentRequest,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Grant cross-hospital or doctor access consent for the patient's records."""
    assert auth.patient is not None
    hosp = get_hospital_by_id(db, payload.hospital_id)
    if hosp.verification_status != "verified" or not hosp.is_active:
        raise InvalidInputError("Consent can only be granted to verified active hospitals.")

    if payload.doctor_id is not None:
        doc = db.get(Doctor, payload.doctor_id)
        if not doc or doc.verification_status != "verified":
            raise InvalidInputError("Selected doctor is not verified.")

    expires_at = (
        utcnow() + timedelta(days=payload.expires_in_days)
        if payload.expires_in_days
        else None
    )
    consent = PatientConsent(
        patient_id=auth.patient.id,
        doctor_id=payload.doctor_id,
        hospital_id=hosp.id,
        consent_status="active",
        expires_at=expires_at,
    )
    db.add(consent)
    db.commit()
    db.refresh(consent)

    record_audit_log(
        db,
        action="patient_consent_granted",
        resource_type="patient_consent",
        resource_id=str(consent.id),
        user_id=auth.user.id,
        hospital_id=hosp.id,
    )
    return {
        "message": "Consent granted successfully.",
        "consent": {
            "id": consent.id,
            "hospital_id": hosp.id,
            "hospital_name": hosp.hospital_name,
            "doctor_id": consent.doctor_id,
            "consent_status": consent.consent_status,
            "granted_at": consent.granted_at.isoformat(),
            "expires_at": consent.expires_at.isoformat() if consent.expires_at else None,
        },
    }


@router.delete("/consents/{consent_id}")
def revoke_patient_consent(
    consent_id: int,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Revoke a previously granted patient consent."""
    assert auth.patient is not None
    consent = db.get(PatientConsent, consent_id)
    if not consent:
        raise ResourceNotFoundError(f"Consent #{consent_id} was not found.")
    if consent.patient_id != auth.patient.id:
        raise AuthorizationError("You can only revoke your own consent records.")

    consent.consent_status = "revoked"
    consent.revoked_at = utcnow()
    db.commit()

    record_audit_log(
        db,
        action="patient_consent_revoked",
        resource_type="patient_consent",
        resource_id=str(consent.id),
        user_id=auth.user.id,
        hospital_id=consent.hospital_id,
    )
    return {"message": "Consent revoked.", "consent_id": consent.id}


# ---------------------------------------------------------------------------
# Patient MRI scan & past report uploads (strictly scoped to own patient_id)
# ---------------------------------------------------------------------------

_ALLOWED_UPLOAD_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".pdf", ".txt"}
_IMAGE_UPLOAD_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
_PATIENT_UPLOADS_ROOT = (PROJECT_ROOT / "outputs" / "patient_uploads").resolve()

_CLASS_EXPLANATIONS = {
    "glioma": (
        "Glioma-like features: Gliomas are growths that arise from the supportive glial cells "
        "in the brain or spinal cord. Further evaluation by a radiologist or neurologist is "
        "important to confirm whether any lesion is actually present and determine its nature."
    ),
    "meningioma": (
        "Meningioma-like features: Meningiomas are growths that typically develop along the "
        "membranes (meninges) surrounding the brain and spinal cord. Many are slow-growing and "
        "benign, but a specialist must review the full scan series to confirm."
    ),
    "pituitary": (
        "Pituitary-region features: The model noted patterns resembling abnormalities near the "
        "pituitary gland at the base of the brain. Specialist imaging review and hormonal "
        "correlation are commonly advised before drawing any conclusion."
    ),
    "notumor": (
        "No tumor pattern detected: The model did not identify strong visual patterns typical "
        "of glioma, meningioma, or pituitary tumors in this image. However, automated screening "
        "cannot rule out subtle conditions, so routine doctor review is still recommended."
    ),
}


def _validate_mri_image_content(raw_bytes: bytes) -> None:
    """Reject corrupted, tiny, colorful, or QR/document images uploaded as MRI scans.

    Lightweight sanity check blocking obvious non-MRI uploads before inference.
    """
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            if width < 64 or height < 64:
                raise InvalidInputError(
                    "Uploaded image is too small to be a brain MRI scan (minimum 64x64 pixels)."
                )
            rgb = np.asarray(
                img.convert("RGB").resize((128, 128), Image.Resampling.NEAREST),
                dtype=np.float32,
            )
    except InvalidInputError:
        raise
    except Exception as exc:
        raise InvalidInputError(
            "Uploaded file is not a valid or readable image."
        ) from exc

    lum = rgb.mean(axis=2)
    channel_spread = rgb.max(axis=2) - rgb.min(axis=2)
    colorful_fraction = float((channel_spread > 25.0).mean())
    fg_mask = lum > 15.0
    fg_colorful_fraction = (
        float((channel_spread[fg_mask] > 25.0).mean()) if fg_mask.any() else 0.0
    )
    if colorful_fraction > 0.05 or fg_colorful_fraction > 0.015:
        raise InvalidInputError(
            "This image contains color or pre-drawn heatmap overlays rather than a raw "
            "grayscale brain MRI scan. Please upload a raw single-slice grayscale brain MRI."
        )

    mean_lum = float(lum.mean())
    white_fraction = float((lum >= 245.0).mean())
    midtone_fraction = float(((lum > 20.0) & (lum < 235.0)).mean())
    if white_fraction > 0.45 and mean_lum > 170.0:
        raise InvalidInputError(
            "This image looks like a bright document, screenshot, or QR code rather than "
            "a brain MRI scan. Please upload a valid brain MRI image."
        )
    if midtone_fraction < 0.10:
        raise InvalidInputError(
            "This image lacks continuous grayscale brain-tissue intensity tones (looks "
            "binary/synthetic such as a QR code or logo). Please upload a valid brain MRI image."
        )


def _build_patient_ai_text(output, summary_service: Optional[SummaryService] = None) -> str:
    """Create a cautious, plain-English text explanation of the AI screening output."""
    pred_key = str(output.predicted_class).lower()
    display_map = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "pituitary": "Pituitary abnormality",
        "notumor": "No Tumor detected",
    }
    display_label = display_map.get(pred_key, str(output.predicted_class))
    conf_pct = round(float(output.prediction_score) * 100.0, 1)
    tumor_pct = round(float(output.tumor_score) * 100.0, 1)
    flag_text = (
        "This scan has been FLAGGED for priority review by a certified radiologist "
        "because the combined tumor probability exceeds the screening threshold."
        if output.flagged
        else "This scan was NOT flagged as high-risk by the automated screening threshold, "
        "though professional review is still recommended."
    )
    explanation = _CLASS_EXPLANATIONS.get(
        pred_key,
        "Please share this scan with a certified radiologist for clinical interpretation.",
    )
    mode_note = (
        "[DEVELOPMENT MOCK OUTPUT — trained model weights are not yet loaded; "
        "these scores and text are simulated for prototype demonstration only.] "
        if output.is_mock
        else ""
    )

    # Optionally enrich via configured text-only LLM service when NOT in mock mode
    if not output.is_mock and summary_service is not None:
        try:
            payload = {
                "predicted_class": output.predicted_class,
                "prediction_score": output.prediction_score,
                "tumor_score": output.tumor_score,
                "flagged": output.flagged,
                "class_scores": output.class_scores,
                "model_version": output.model_version,
                "disclaimer": SUMMARY_DISCLAIMER,
            }
            if summary_service._summary_fn is not None:
                llm_out = summary_service._summary_fn(payload)
                if isinstance(llm_out, str) and llm_out.strip():
                    return llm_out.strip()
        except Exception:
            pass

    return (
        f"{mode_note}"
        f"Preliminary Screening Result: {display_label} "
        f"(confidence: {conf_pct}%, combined tumor likelihood: {tumor_pct}%).\n\n"
        f"What this means: {explanation}\n\n"
        f"Review Status: {flag_text}\n\n"
        f"Important: {SUMMARY_DISCLAIMER}"
    )


def _run_upload_ai_analysis(
    db: Session,
    upload_row: PatientUpload,
    model_service: ModelService,
    gradcam_service: GradCAMService,
    summary_service: SummaryService,
) -> PatientUpload:
    """Execute model inference, optional Grad-CAM, and text summary on an uploaded MRI image."""
    ext = Path(upload_row.original_filename).suffix.lower()
    if ext not in _IMAGE_UPLOAD_EXTS:
        upload_row.analysis_status = "not_applicable"
        upload_row.ai_summary = (
            "Automatic MRI image classification applies to image files (PNG, JPG, JPEG, WEBP). "
            "This document has been saved in your Reports archive."
        )
        db.commit()
        db.refresh(upload_row)
        return upload_row

    image_path = (PROJECT_ROOT / upload_row.stored_path).resolve()
    analysis_key = f"UP_{upload_row.id}_{upload_row.patient_id}"
    try:
        output = model_service.predict_image(analysis_key, image_path)
        heatmap_rel: Optional[str] = None
        try:
            heatmap_rel = gradcam_service.generate_heatmap(
                analysis_id=analysis_key,
                image_path=image_path,
                predicted_class=output.predicted_class,
                is_mock=output.is_mock,
            )
        except Exception:
            heatmap_rel = None

        upload_row.analysis_status = "completed"
        upload_row.predicted_class = output.predicted_class
        upload_row.confidence_score = float(output.prediction_score)
        upload_row.tumor_score = float(output.tumor_score)
        upload_row.flagged = bool(output.flagged)
        upload_row.class_scores = dict(output.class_scores)
        upload_row.ai_summary = _build_patient_ai_text(output, summary_service)
        upload_row.is_mock = bool(output.is_mock)
        upload_row.heatmap_path = heatmap_rel
        upload_row.analyzed_at = utcnow()
    except Exception as exc:
        upload_row.analysis_status = "failed"
        upload_row.ai_summary = (
            f"AI analysis could not be completed right now ({exc}). "
            "Your MRI scan is safely saved and can be re-analyzed later."
        )

    db.commit()
    db.refresh(upload_row)
    return upload_row


def _sync_upload_to_analysis(
    db: Session,
    upload_row: PatientUpload,
    hospital_id: Optional[int],
) -> Optional[AnalysisResult]:
    """Create or update linked MRIImage, AnalysisResult, and AISummary so the
    uploaded MRI scan & AI text finding appear in the Doctor's Dashboard for approval.
    """
    if upload_row.analysis_status != "completed":
        return None

    image_id = f"PATUP_{upload_row.id}_{upload_row.patient_id}"
    mri = db.get(MRIImage, image_id)
    if not mri:
        mri = MRIImage(
            image_id=image_id,
            image_path=upload_row.stored_path,
            dataset_split="patient_upload",
        )
        db.add(mri)
        db.flush()
    else:
        mri.image_path = upload_row.stored_path

    analysis: Optional[AnalysisResult] = (
        db.get(AnalysisResult, upload_row.analysis_id)
        if upload_row.analysis_id
        else None
    )
    if not analysis:
        analysis_id = f"ANL_PAT_{upload_row.id}_{uuid.uuid4().hex[:6].upper()}"
        analysis = AnalysisResult(
            analysis_id=analysis_id,
            image_id=image_id,
            hospital_id=hospital_id,
            patient_id=upload_row.patient_id,
            doctor_id=None,
            predicted_class=upload_row.predicted_class or "unknown",
            prediction_score=float(upload_row.confidence_score or 0.0),
            tumor_score=float(upload_row.tumor_score or 0.0),
            flagged=bool(upload_row.flagged),
            class_scores=dict(upload_row.class_scores or {}),
            model_version="MOCK-DEV-ONLY" if upload_row.is_mock else "patient-upload",
            heatmap_path=upload_row.heatmap_path,
            inference_time=0.0,
            is_mock=bool(upload_row.is_mock),
            review_status="pending",
        )
        db.add(analysis)
        db.flush()
        upload_row.analysis_id = analysis.analysis_id
    else:
        analysis.hospital_id = hospital_id
        analysis.predicted_class = upload_row.predicted_class or analysis.predicted_class
        analysis.prediction_score = float(upload_row.confidence_score or 0.0)
        analysis.tumor_score = float(upload_row.tumor_score or 0.0)
        analysis.flagged = bool(upload_row.flagged)
        analysis.class_scores = dict(upload_row.class_scores or {})
        analysis.heatmap_path = upload_row.heatmap_path
        analysis.is_mock = bool(upload_row.is_mock)

    if hospital_id is not None:
        upload_row.sent_to_hospital_id = hospital_id

    if upload_row.ai_summary:
        existing_summary = db.scalar(
            select(AISummary)
            .where(AISummary.analysis_id == analysis.analysis_id)
            .order_by(AISummary.created_at.desc())
        )
        if not existing_summary:
            db.add(
                AISummary(
                    summary_id=f"SUM_PAT_{upload_row.id}_{uuid.uuid4().hex[:6].upper()}",
                    analysis_id=analysis.analysis_id,
                    generated_summary=upload_row.ai_summary,
                    model_name="MOCK-DEV-ONLY" if upload_row.is_mock else "neuroassist-ai",
                    is_mock=bool(upload_row.is_mock),
                )
            )
        else:
            existing_summary.generated_summary = upload_row.ai_summary

    db.commit()
    db.refresh(upload_row)
    db.refresh(analysis)
    return analysis


def _derive_exam_status(u: PatientUpload, review_status: Optional[str]) -> str:
    """Return patient-safe examination status label for strict Section 18 tracking."""
    if review_status in ("accepted", "corrected"):
        return "Report published" if not u.is_mock else "Report published (requires re-review: mock AI)"
    if review_status == "rejected":
        return "Awaiting radiologist review"
    if u.is_mock and u.analysis_status == "completed":
        return "Flagged for re-review (simulated mock output)"
    if u.analysis_status == "completed":
        if u.sent_to_hospital_id:
            return "Awaiting radiologist review"
        return "AI analysis completed"
    if u.analysis_status == "in_progress":
        return "AI analysis in progress"
    if u.sent_to_hospital_id:
        return "Doctor assigned"
    return "Submitted"


def _serialize_upload(u: PatientUpload, db: Optional[Session] = None) -> dict:
    sent_hospital_name = None
    review_status = None
    assigned_doctor_name = None
    is_approved = False
    if db is not None:
        if u.sent_to_hospital_id is not None:
            hosp = db.get(Hospital, u.sent_to_hospital_id)
            sent_hospital_name = hosp.hospital_name if hosp else None
        if u.analysis_id:
            anl = db.get(AnalysisResult, u.analysis_id)
            if anl:
                review_status = anl.review_status
                is_approved = review_status in ("accepted", "corrected")
                if anl.doctor_id:
                    doc = db.get(Doctor, anl.doctor_id)
                    if doc:
                        from backend.database.models import User as _User
                        du = db.get(_User, doc.user_id)
                        assigned_doctor_name = du.full_name if du else doc.doctor_id

    # Clinical safety: NEVER expose raw unapproved AI diagnoses, tumor scores,
    # unapproved summaries, or internal Grad-CAM heatmaps to patients.
    return {
        "id": u.id,
        "upload_type": u.upload_type,
        "title": u.title,
        "notes": u.notes,
        "original_filename": u.original_filename,
        "mime_type": u.mime_type,
        "size_bytes": u.size_bytes,
        "uploaded_at": u.uploaded_at.isoformat() if u.uploaded_at else None,
        "download_url": f"/api/v1/patients/uploads/{u.id}/file",
        "examination_status": _derive_exam_status(u, review_status),
        "analysis_status": u.analysis_status,
        "is_mock": bool(u.is_mock),
        "needs_rereview_mock": bool(u.is_mock and u.analysis_status == "completed"),
        "analyzed_at": u.analyzed_at.isoformat() if u.analyzed_at else None,
        "analysis_id": u.analysis_id,
        "sent_to_hospital_id": u.sent_to_hospital_id,
        "sent_to_hospital_name": sent_hospital_name,
        "assigned_radiologist": assigned_doctor_name,
        "review_status": review_status or "submitted",
        "is_approved": is_approved,
        "disclaimer": SUMMARY_DISCLAIMER,
    }


@router.get("/uploads")
def list_patient_uploads(
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """List MRI scan images and past medical reports uploaded by this patient."""
    assert auth.patient is not None
    rows = db.scalars(
        select(PatientUpload)
        .where(PatientUpload.patient_id == auth.patient.id)
        .order_by(PatientUpload.uploaded_at.desc())
    ).all()
    return {"items": [_serialize_upload(r, db) for r in rows], "total": len(rows)}


def _resolve_hospital_for_patient(
    db: Session,
    patient,
    explicit_hospital_id: Optional[int] = None,
) -> Optional[int]:
    """Resolve a verified active hospital ID from explicit choice, preferred_hospital_id,
    or case-insensitive match against the patient's typed hospital_name.
    """
    from sqlalchemy import func

    if explicit_hospital_id is not None:
        hosp = db.get(Hospital, int(explicit_hospital_id))
        if hosp and hosp.verification_status == "verified" and hosp.is_active:
            return hosp.id
    if patient.preferred_hospital_id is not None:
        hosp = db.get(Hospital, int(patient.preferred_hospital_id))
        if hosp and hosp.verification_status == "verified" and hosp.is_active:
            return hosp.id
    typed = (patient.hospital_name or "").strip().lower()
    if typed:
        hosp = db.scalar(
            select(Hospital).where(
                func.lower(Hospital.hospital_name) == typed,
                Hospital.verification_status == "verified",
                Hospital.is_active.is_(True),
            )
        )
        if hosp:
            patient.preferred_hospital_id = hosp.id
            db.flush()
            return hosp.id
    return None


@router.post("/uploads", status_code=status.HTTP_201_CREATED)
async def upload_patient_file(
    file: UploadFile = File(...),
    upload_type: str = Form(default="mri_scan"),
    title: str = Form(default=""),
    notes: str = Form(default=""),
    hospital_id: Optional[int] = Form(default=None),
    auto_analyze: bool = Form(default=True),
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
    model_service: ModelService = Depends(get_model_service),
    gradcam_service: GradCAMService = Depends(get_gradcam_service),
    summary_service: SummaryService = Depends(get_summary_service),
):
    """Upload a patient's MRI scan image or past medical report document.

    Uploaded MRI scans are stored securely and queued for authorized doctor
    review. Raw unapproved AI outputs are never exposed to the patient portal.
    """
    assert auth.patient is not None
    norm_type = (upload_type or "mri_scan").strip().lower()
    if norm_type not in ("mri_scan", "past_report"):
        raise InvalidInputError("upload_type must be 'mri_scan' or 'past_report'.")

    orig_name = Path(file.filename or "upload").name
    ext = Path(orig_name).suffix.lower()
    if ext not in _ALLOWED_UPLOAD_EXTS:
        raise InvalidInputError(
            f"Unsupported file format '{ext or 'none'}'. Allowed: PNG, JPG, JPEG, WEBP, PDF, TXT."
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise InvalidInputError("Uploaded file is empty.")
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise InvalidInputError("File exceeds maximum allowed size of 20 MB.")

    if norm_type == "mri_scan" and ext in _IMAGE_UPLOAD_EXTS:
        _validate_mri_image_content(raw_bytes)

    patient_dir = (_PATIENT_UPLOADS_ROOT / auth.patient.patient_id).resolve()
    if _PATIENT_UPLOADS_ROOT not in patient_dir.parents:
        raise InvalidInputError("Invalid upload destination path.")
    patient_dir.mkdir(parents=True, exist_ok=True)

    stored_name = f"{uuid.uuid4().hex}{ext}"
    dest = (patient_dir / stored_name).resolve()
    if patient_dir not in dest.parents:
        raise InvalidInputError("Invalid upload filename.")
    dest.write_bytes(raw_bytes)

    guessed_mime, _ = mimetypes.guess_type(orig_name)
    mime = file.content_type or guessed_mime or "application/octet-stream"
    rel_path = dest.relative_to(PROJECT_ROOT).as_posix()

    clean_title = (title or "").strip() or Path(orig_name).stem
    upload_row = PatientUpload(
        patient_id=auth.patient.id,
        upload_type=norm_type,
        title=clean_title[:200],
        notes=(notes or "").strip()[:2000] or None,
        original_filename=orig_name[:255],
        stored_path=rel_path,
        mime_type=mime[:100],
        size_bytes=len(raw_bytes),
    )
    db.add(upload_row)
    db.commit()
    db.refresh(upload_row)

    # Automatically run AI analysis for MRI scan images AND route to Doctor Dashboard
    target_hospital_id = _resolve_hospital_for_patient(db, auth.patient, hospital_id)

    if auto_analyze and norm_type == "mri_scan":
        upload_row = _run_upload_ai_analysis(
            db, upload_row, model_service, gradcam_service, summary_service
        )
        if upload_row.analysis_status == "completed":
            _sync_upload_to_analysis(db, upload_row, target_hospital_id)

    record_audit_log(
        db,
        action="patient_file_uploaded",
        resource_type="patient_upload",
        resource_id=str(upload_row.id),
        user_id=auth.user.id,
        hospital_id=target_hospital_id,
        details={
            "upload_type": norm_type,
            "filename": orig_name,
            "size_bytes": len(raw_bytes),
            "analysis_status": upload_row.analysis_status,
            "analysis_id": upload_row.analysis_id,
        },
    )
    msg = (
        "MRI examination submitted and routed to your hospital for doctor review."
        if (upload_row.analysis_status == "completed" and upload_row.sent_to_hospital_id)
        else "MRI examination submitted. Select a verified hospital to request radiologist review."
        if upload_row.analysis_status == "completed"
        else "File uploaded successfully."
    )
    return {
        "message": msg,
        "upload": _serialize_upload(upload_row, db),
    }


class SendForReviewRequest(BaseModel):
    hospital_id: Optional[int] = Field(default=None)


@router.post("/uploads/{upload_id}/send-for-review")
def send_patient_upload_for_review(
    upload_id: int,
    payload: SendForReviewRequest,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
    model_service: ModelService = Depends(get_model_service),
    gradcam_service: GradCAMService = Depends(get_gradcam_service),
    summary_service: SummaryService = Depends(get_summary_service),
):
    """Send an uploaded MRI scan & AI text finding to a verified hospital's Doctor Dashboard."""
    assert auth.patient is not None
    row = db.get(PatientUpload, upload_id)
    if not row:
        raise ResourceNotFoundError(f"Upload #{upload_id} was not found.")
    if row.patient_id != auth.patient.id:
        raise AuthorizationError("You can only send your own uploaded scans for review.")

    target_hid = payload.hospital_id or row.sent_to_hospital_id or auth.patient.preferred_hospital_id
    if target_hid is None:
        raise InvalidInputError("Please select a verified hospital to send this scan for doctor approval.")
    hosp = get_hospital_by_id(db, int(target_hid))
    if hosp.verification_status != "verified" or not hosp.is_active:
        raise InvalidInputError("Selected hospital is not verified or active.")

    if row.analysis_status != "completed":
        row = _run_upload_ai_analysis(db, row, model_service, gradcam_service, summary_service)
    if row.analysis_status != "completed":
        raise InvalidInputError("Only MRI scan images with completed AI analysis can be sent for doctor review.")

    analysis = _sync_upload_to_analysis(db, row, hosp.id)
    record_audit_log(
        db,
        action="patient_sent_upload_for_review",
        resource_type="analysis_result",
        resource_id=analysis.analysis_id if analysis else str(row.id),
        user_id=auth.user.id,
        hospital_id=hosp.id,
        details={"upload_id": row.id},
    )
    return {
        "message": f"Sent to {hosp.hospital_name} for doctor approval.",
        "upload": _serialize_upload(row, db),
    }


@router.post("/uploads/{upload_id}/analyze")
def analyze_patient_upload(
    upload_id: int,
    auth: AuthContext = Depends(require_patient),
):
    """Clinical AI analysis is restricted to authorized doctors only."""
    raise AuthorizationError(
        "Clinical AI analysis can only be initiated or re-run by an authorized doctor. "
        "Please click 'Send to Doctor' to request radiologist review.",
        error_code="doctor_only_analysis",
    )


@router.get("/uploads/{upload_id}/heatmap")
def get_patient_upload_heatmap(
    upload_id: int,
    auth: AuthContext = Depends(require_patient),
):
    """Internal Grad-CAM attention heatmaps are restricted to authorized doctors."""
    raise AuthorizationError(
        "Internal Grad-CAM attention visualizations are only available to authorized doctors.",
        error_code="doctor_only_heatmap",
    )


@router.get("/uploads/{upload_id}/file")
def download_patient_upload(
    upload_id: int,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Download an uploaded file belonging strictly to the authenticated patient."""
    assert auth.patient is not None
    row = db.get(PatientUpload, upload_id)
    if not row:
        raise ResourceNotFoundError(f"Upload #{upload_id} was not found.")
    if row.patient_id != auth.patient.id:
        raise AuthorizationError("You can only access your own uploaded files.")

    file_path = (PROJECT_ROOT / row.stored_path).resolve()
    if _PATIENT_UPLOADS_ROOT not in file_path.parents or not file_path.is_file():
        raise ResourceNotFoundError("Stored file could not be found on disk.")

    return FileResponse(
        path=str(file_path),
        media_type=row.mime_type or "application/octet-stream",
        filename=row.original_filename,
    )


@router.delete("/uploads/{upload_id}")
def delete_patient_upload(
    upload_id: int,
    auth: AuthContext = Depends(require_patient),
    db: Session = Depends(get_db),
):
    """Delete an uploaded file belonging strictly to the authenticated patient."""
    assert auth.patient is not None
    row = db.get(PatientUpload, upload_id)
    if not row:
        raise ResourceNotFoundError(f"Upload #{upload_id} was not found.")
    if row.patient_id != auth.patient.id:
        raise AuthorizationError("You can only delete your own uploaded files.")

    file_path = (PROJECT_ROOT / row.stored_path).resolve()
    if _PATIENT_UPLOADS_ROOT in file_path.parents and file_path.is_file():
        try:
            file_path.unlink()
        except OSError:
            pass

    db.delete(row)
    db.commit()
    record_audit_log(
        db,
        action="patient_file_deleted",
        resource_type="patient_upload",
        resource_id=str(upload_id),
        user_id=auth.user.id,
    )
    return {"message": "Upload deleted.", "upload_id": upload_id}
