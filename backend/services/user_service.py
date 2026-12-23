"""User, Doctor, Patient profile serialization and initial Super Admin seeding."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.database.models import Doctor, Hospital, Patient, User
from backend.services.hospital_service import get_doctor_affiliations, serialize_hospital
from backend.utils.security import hash_password, normalize_and_validate_email

logger = logging.getLogger(__name__)


def generate_patient_code(db: Session) -> str:
    """Generate unique patient identifier like NA-PAT-000001."""
    max_id = db.scalar(select(func.max(Patient.id))) or 0
    return f"NA-PAT-{max_id + 1:06d}"


def generate_doctor_code(db: Session) -> str:
    """Generate unique doctor identifier like NA-DOC-000001."""
    max_id = db.scalar(select(func.max(Doctor.id))) or 0
    return f"NA-DOC-{max_id + 1:06d}"


def serialize_user_safe(
    user: User,
    *,
    doctor: Optional[Doctor] = None,
    patient: Optional[Patient] = None,
    affiliations: Optional[List[Dict[str, Any]]] = None,
    active_hospital_id: Optional[int] = None,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """Serialize user profile WITHOUT password_hash or secrets."""
    payload: Dict[str, Any] = {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "phone": user.phone,
        "role": user.role,
        "is_active": bool(user.is_active),
        "email_verified": bool(user.email_verified),
        "verification_status": user.verification_status,
        "active_hospital_id": active_hospital_id,
        "created_at": user.created_at.isoformat() if user.created_at else None,
        "updated_at": user.updated_at.isoformat() if user.updated_at else None,
        "last_login": user.last_login.isoformat() if user.last_login else None,
    }

    if user.role == "doctor":
        doc = doctor or user.doctor_profile
        if doc is None and db is not None:
            doc = db.scalar(select(Doctor).where(Doctor.user_id == user.id))
        if doc:
            doc_affiliations = (
                affiliations
                if affiliations is not None
                else (get_doctor_affiliations(db, doc) if db is not None else [])
            )
            payload["doctor"] = {
                "id": doc.id,
                "doctor_id": doc.doctor_id,
                "medical_registration_number": doc.medical_registration_number,
                "registration_authority": doc.registration_authority,
                "specialization": doc.specialization,
                "qualification": doc.qualification,
                "experience_years": doc.experience_years,
                "gender": doc.gender,
                "state": doc.state,
                "city": doc.city,
                "hospital_name": doc.hospital_name,
                "hospital_address": doc.hospital_address,
                "verification_status": doc.verification_status,
                "affiliations": doc_affiliations,
            }
            if active_hospital_id is not None and db is not None:
                active_hosp = db.get(Hospital, active_hospital_id)
                payload["active_hospital"] = (
                    serialize_hospital(active_hosp) if active_hosp else None
                )

    elif user.role == "patient":
        pat = patient or user.patient_profile
        if pat is None and db is not None:
            pat = db.scalar(select(Patient).where(Patient.user_id == user.id))
        if pat:
            pref_hosp = None
            if pat.preferred_hospital_id is not None and db is not None:
                hosp = db.get(Hospital, pat.preferred_hospital_id)
                pref_hosp = serialize_hospital(hosp) if hosp else None
            payload["patient"] = {
                "id": pat.id,
                "patient_id": pat.patient_id,
                "date_of_birth": pat.date_of_birth.isoformat() if pat.date_of_birth else None,
                "gender": pat.gender,
                "city": pat.city,
                "state": pat.state,
                "preferred_hospital_id": pat.preferred_hospital_id,
                "preferred_hospital": pref_hosp,
                "hospital_name": pat.hospital_name,
                "hospital_address": pat.hospital_address,
            }

    return payload


def ensure_initial_super_admin(db: Session, settings: Settings) -> Optional[User]:
    """Idempotently create the initial Super Admin from environment variables."""
    admin_email_raw = (settings.admin_email or "").strip()
    admin_password = settings.admin_password or ""
    if (
        not admin_email_raw
        or not admin_password
        or admin_password == "replace_with_secure_password"
    ):
        logger.info(
            "Initial Super Admin skipped (ADMIN_EMAIL / ADMIN_PASSWORD not configured)."
        )
        return None

    email = normalize_and_validate_email(admin_email_raw)
    existing = db.scalar(select(User).where(User.email == email))
    if existing:
        return existing

    admin = User(
        full_name=(settings.admin_full_name or "Platform Super Admin").strip(),
        email=email,
        phone="0000000000",
        password_hash=hash_password(admin_password),
        role="super_admin",
        is_active=True,
        email_verified=True,
        verification_status="verified",
    )
    db.add(admin)
    db.commit()
    db.refresh(admin)
    logger.info("Initial Super Admin account created for email=%s", email)
    return admin
