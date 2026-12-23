"""Doctor profile, authorized patient listing, and hospital affiliation request routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.database.models import (
    AnalysisResult,
    DoctorHospital,
    Patient,
    PatientConsent,
    User,
)
from backend.services.hospital_service import get_hospital_by_id, serialize_hospital
from backend.services.user_service import serialize_user_safe
from backend.utils.exceptions import ConflictError, InvalidInputError
from backend.utils.permissions import (
    AuthContext,
    record_audit_log,
    require_role,
    require_verified_doctor,
)
from backend.utils.security import ensure_utc, utcnow, validate_phone

router = APIRouter(prefix="/doctors", tags=["Doctors"])


class DoctorProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=180)
    phone: Optional[str] = Field(default=None, min_length=7, max_length=32)
    qualification: Optional[str] = Field(default=None, min_length=2, max_length=200)
    experience_years: Optional[int] = Field(default=None, ge=0, le=80)
    city: Optional[str] = Field(default=None, min_length=2, max_length=100)
    state: Optional[str] = Field(default=None, min_length=2, max_length=100)
    gender: Optional[str] = Field(default=None, max_length=32)


class RequestAffiliationPayload(BaseModel):
    hospital_id: int


@router.get("/me")
def get_doctor_profile(
    auth: AuthContext = Depends(require_role("doctor")),
    db: Session = Depends(get_db),
):
    """Return the authenticated doctor's profile (including pending verification state)."""
    return {
        "user": serialize_user_safe(
            auth.user,
            doctor=auth.doctor,
            active_hospital_id=auth.active_hospital_id,
            db=db,
        )
    }


@router.put("/me")
def update_doctor_profile(
    payload: DoctorProfileUpdateRequest,
    auth: AuthContext = Depends(require_role("doctor")),
    db: Session = Depends(get_db),
):
    """Update editable fields on the authenticated doctor's profile."""
    doctor = auth.doctor
    assert doctor is not None

    if payload.full_name is not None:
        auth.user.full_name = payload.full_name.strip()
    if payload.phone is not None:
        auth.user.phone = validate_phone(payload.phone)
    if payload.qualification is not None:
        doctor.qualification = payload.qualification.strip()
    if payload.experience_years is not None:
        doctor.experience_years = payload.experience_years
    if payload.city is not None:
        doctor.city = payload.city.strip()
    if payload.state is not None:
        doctor.state = payload.state.strip()
    if payload.gender is not None:
        doctor.gender = payload.gender.strip() or None

    db.commit()
    db.refresh(auth.user)
    db.refresh(doctor)
    record_audit_log(
        db,
        action="doctor_profile_updated",
        resource_type="doctor",
        resource_id=doctor.doctor_id,
        user_id=auth.user.id,
        hospital_id=auth.active_hospital_id,
    )
    return {
        "message": "Doctor profile updated.",
        "user": serialize_user_safe(
            auth.user,
            doctor=doctor,
            active_hospital_id=auth.active_hospital_id,
            db=db,
        ),
    }


@router.get("/patients")
def list_authorized_patients(
    auth: AuthContext = Depends(require_verified_doctor),
    db: Session = Depends(get_db),
):
    """List patients authorized for the doctor's active hospital (hospital-isolated)."""
    assert auth.doctor is not None
    active_hid = auth.active_hospital_id

    # Patients with analyses at this active hospital
    analysis_patient_ids = set(
        db.scalars(
            select(AnalysisResult.patient_id).where(
                AnalysisResult.hospital_id == active_hid,
                AnalysisResult.patient_id.is_not(None),
            )
        ).all()
    )

    # Patients who granted explicit active consent to this hospital or doctor
    now = utcnow()
    consents = db.scalars(
        select(PatientConsent).where(
            PatientConsent.consent_status == "active",
            PatientConsent.revoked_at.is_(None),
            PatientConsent.hospital_id == active_hid,
        )
    ).all()
    consent_patient_ids = {
        c.patient_id
        for c in consents
        if (c.expires_at is None or ensure_utc(c.expires_at) > now)
        and (c.doctor_id is None or c.doctor_id == auth.doctor.id)
    }

    # Also include patients whose preferred hospital is this active hospital
    pref_patient_ids = set(
        db.scalars(
            select(Patient.id).where(Patient.preferred_hospital_id == active_hid)
        ).all()
    )

    allowed_ids = analysis_patient_ids | consent_patient_ids | pref_patient_ids
    patients = (
        db.scalars(select(Patient).where(Patient.id.in_(allowed_ids))).all()
        if allowed_ids
        else []
    )

    items = []
    for pat in patients:
        pat_user = db.get(User, pat.user_id)
        if not pat_user:
            continue
        analysis_count = len(
            db.scalars(
                select(AnalysisResult.analysis_id).where(
                    AnalysisResult.patient_id == pat.id,
                    AnalysisResult.hospital_id == active_hid,
                )
            ).all()
        )
        items.append(
            {
                "id": pat.id,
                "patient_id": pat.patient_id,
                "full_name": pat_user.full_name,
                "city": pat.city,
                "state": pat.state,
                "gender": pat.gender,
                "date_of_birth": pat.date_of_birth.isoformat() if pat.date_of_birth else None,
                "analyses_at_hospital": analysis_count,
                "has_active_consent": pat.id in consent_patient_ids,
            }
        )

    return {"items": items, "total": len(items), "active_hospital_id": active_hid}


@router.post("/request-affiliation", status_code=status.HTTP_201_CREATED)
def request_hospital_affiliation(
    payload: RequestAffiliationPayload,
    auth: AuthContext = Depends(require_role("doctor")),
    db: Session = Depends(get_db),
):
    """Submit a request to affiliate with an additional verified hospital."""
    assert auth.doctor is not None
    hospital = get_hospital_by_id(db, payload.hospital_id)
    if hospital.verification_status != "verified" or not hospital.is_active:
        raise InvalidInputError(
            "You can only request affiliation with verified, active hospitals."
        )

    existing = db.scalar(
        select(DoctorHospital).where(
            DoctorHospital.doctor_id == auth.doctor.id,
            DoctorHospital.hospital_id == hospital.id,
        )
    )
    if existing:
        raise ConflictError(
            f"An affiliation request with '{hospital.hospital_name}' already exists "
            f"(status={existing.affiliation_status}).",
            error_code="duplicate_affiliation",
        )

    aff = DoctorHospital(
        doctor_id=auth.doctor.id,
        hospital_id=hospital.id,
        affiliation_status="pending",
    )
    db.add(aff)
    db.commit()
    db.refresh(aff)

    record_audit_log(
        db,
        action="doctor_affiliation_requested",
        resource_type="doctor_hospital",
        resource_id=str(aff.id),
        user_id=auth.user.id,
        hospital_id=hospital.id,
    )
    return {
        "message": "Hospital affiliation request submitted for Super Admin approval.",
        "affiliation_id": aff.id,
        "affiliation_status": aff.affiliation_status,
        "hospital": serialize_hospital(hospital),
    }
