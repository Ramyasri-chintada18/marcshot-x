"""Authentication, RBAC, hospital isolation, and audit-logging helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import Settings, get_settings
from backend.database.connection import get_db
from backend.database.models import (
    AnalysisResult,
    AuditLog,
    AuthSession,
    Doctor,
    DoctorHospital,
    Hospital,
    Patient,
    PatientConsent,
    User,
)
from backend.utils.exceptions import AuthenticationError, AuthorizationError
from backend.utils.security import decode_access_token, ensure_utc, utcnow


@dataclass
class AuthContext:
    """Resolved authenticated caller context attached to protected endpoints."""

    user: User
    role: str
    session: AuthSession
    active_hospital_id: Optional[int]
    doctor: Optional[Doctor] = None
    patient: Optional[Patient] = None
    authorized_hospital_ids: Set[int] = field(default_factory=set)

    @property
    def user_id(self) -> int:
        return self.user.id


def _get_settings_from_request(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def record_audit_log(
    db: Session,
    *,
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    user_id: Optional[int] = None,
    hospital_id: Optional[int] = None,
    details: Optional[Dict[str, Any]] = None,
) -> AuditLog:
    """Persist an immutable audit log entry (never store secrets or password hashes)."""
    safe_details = None
    if isinstance(details, dict):
        redacted_keys = {"password", "password_hash", "token", "refresh_token", "secret", "api_key"}
        safe_details = {
            k: ("[REDACTED]" if k.lower() in redacted_keys else v)
            for k, v in details.items()
        }
    entry = AuditLog(
        user_id=user_id,
        hospital_id=hospital_id,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id) if resource_id is not None else None,
        details=safe_details,
    )
    db.add(entry)
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    return entry


def get_authorized_hospital_ids_for_doctor(db: Session, doctor: Doctor) -> Set[int]:
    """Return hospital IDs where the doctor has an approved affiliation to a verified active hospital."""
    rows = db.scalars(
        select(DoctorHospital.hospital_id)
        .join(Hospital, Hospital.id == DoctorHospital.hospital_id)
        .where(
            DoctorHospital.doctor_id == doctor.id,
            DoctorHospital.affiliation_status == "approved",
            Hospital.verification_status == "verified",
            Hospital.is_active.is_(True),
        )
    ).all()
    return {int(hid) for hid in rows}


def _extract_bearer_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise AuthenticationError(
            "Missing Bearer access token.", error_code="missing_token"
        )
    token = auth_header[7:].strip()
    if not token:
        raise AuthenticationError(
            "Empty Bearer access token.", error_code="missing_token"
        )
    return token


def get_current_auth(
    request: Request,
    db: Session = Depends(get_db),
) -> AuthContext:
    """Validate Bearer JWT, active server session, user status, and hospital scope."""
    settings = _get_settings_from_request(request)
    token = _extract_bearer_token(request)
    payload = decode_access_token(token, settings)

    try:
        user_id = int(payload["sub"])
        session_id = int(payload["sid"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AuthenticationError("Malformed token claims.", error_code="invalid_token") from exc

    session = db.get(AuthSession, session_id)
    if (
        not session
        or session.user_id != user_id
        or session.revoked_at is not None
        or ensure_utc(session.expires_at) <= utcnow()
    ):
        raise AuthenticationError(
            "Session has been revoked or expired. Please log in again.",
            error_code="session_invalid",
        )

    user = db.get(User, user_id)
    if not user or not user.is_active:
        raise AuthenticationError(
            "User account is inactive or no longer exists.",
            error_code="account_inactive",
        )

    if payload.get("role") != user.role:
        raise AuthenticationError("Token role mismatch.", error_code="invalid_token")

    doctor: Optional[Doctor] = None
    patient: Optional[Patient] = None
    authorized_hospitals: Set[int] = set()
    active_hospital_id: Optional[int] = session.active_hospital_id

    if user.role == "doctor":
        doctor = db.scalar(select(Doctor).where(Doctor.user_id == user.id))
        if doctor:
            authorized_hospitals = get_authorized_hospital_ids_for_doctor(db, doctor)
            if active_hospital_id is not None and active_hospital_id not in authorized_hospitals:
                # Never trust stale hospital_id claim if affiliation was revoked
                active_hospital_id = None
    elif user.role == "patient":
        patient = db.scalar(select(Patient).where(Patient.user_id == user.id))
        # Patients may filter by hospital optionally, never locked to one hospital

    return AuthContext(
        user=user,
        role=user.role,
        session=session,
        active_hospital_id=active_hospital_id,
        doctor=doctor,
        patient=patient,
        authorized_hospital_ids=authorized_hospitals,
    )


def require_role(*allowed_roles: str):
    """Dependency factory enforcing exact role membership."""
    allowed = set(allowed_roles)

    def _checker(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
        if auth.role not in allowed:
            raise AuthorizationError(
                f"Access denied. Required role: {', '.join(sorted(allowed))}.",
                error_code="role_forbidden",
            )
        return auth

    return _checker


def require_verified_doctor(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
    """Require an authenticated, verified doctor with an active verified hospital context."""
    if auth.role != "doctor" or auth.doctor is None:
        raise AuthorizationError(
            "Only registered doctors can access clinical endpoints.",
            error_code="doctor_required",
        )
    if (
        auth.user.verification_status != "verified"
        or auth.doctor.verification_status != "verified"
    ):
        raise AuthorizationError(
            "Your doctor account is pending verification by the Super Admin. "
            "Clinical permissions are disabled until verified.",
            error_code="doctor_unverified",
        )
    if not auth.authorized_hospital_ids:
        raise AuthorizationError(
            "No approved affiliation with a verified active hospital found.",
            error_code="hospital_affiliation_required",
        )
    if auth.active_hospital_id is None:
        raise AuthorizationError(
            "Please select an authorized hospital before accessing clinical data.",
            error_code="active_hospital_required",
        )
    return auth


def require_patient(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
    """Require an authenticated patient account."""
    if auth.role != "patient" or auth.patient is None:
        raise AuthorizationError(
            "Only patients can access this endpoint.",
            error_code="patient_required",
        )
    return auth


def require_super_admin(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
    """Require an authenticated Super Admin account."""
    if auth.role != "super_admin":
        raise AuthorizationError(
            "Super Admin privileges are required for this action.",
            error_code="admin_required",
        )
    return auth


def require_doctor_or_admin(auth: AuthContext = Depends(get_current_auth)) -> AuthContext:
    """Allow verified doctors or Super Admins (for aggregate non-PHI metrics only)."""
    if auth.role == "super_admin":
        return auth
    return require_verified_doctor(auth)


def has_active_consent(
    db: Session,
    *,
    patient_id: int,
    hospital_id: Optional[int] = None,
    doctor_id: Optional[int] = None,
) -> bool:
    """Check whether a patient has granted active, non-expired consent."""
    now = utcnow()
    consents = db.scalars(
        select(PatientConsent).where(
            PatientConsent.patient_id == patient_id,
            PatientConsent.consent_status == "active",
            PatientConsent.revoked_at.is_(None),
        )
    ).all()
    for consent in consents:
        if consent.expires_at is not None and ensure_utc(consent.expires_at) <= now:
            continue
        hospital_match = hospital_id is None or consent.hospital_id == hospital_id
        doctor_match = consent.doctor_id is None or (
            doctor_id is not None and consent.doctor_id == doctor_id
        )
        if hospital_match and doctor_match:
            return True
    return False


def verify_analysis_access_for_doctor(
    db: Session,
    auth: AuthContext,
    analysis: AnalysisResult,
) -> None:
    """Enforce strict hospital-level isolation on MRI analysis records."""
    assert auth.doctor is not None
    if analysis.hospital_id is None:
        # Legacy/unassigned research dataset records created before hospital tagging:
        # only visible to verified doctors who created them or if unassigned.
        if analysis.doctor_id is not None and analysis.doctor_id != auth.doctor.id:
            raise AuthorizationError(
                "You do not have access to another doctor's analysis record.",
                error_code="hospital_isolation_denied",
            )
        return

    if analysis.hospital_id == auth.active_hospital_id:
        return

    # Cross-hospital access requires active affiliation OR active patient consent
    if (
        analysis.patient_id is not None
        and auth.active_hospital_id is not None
        and has_active_consent(
            db,
            patient_id=analysis.patient_id,
            hospital_id=analysis.hospital_id,
            doctor_id=auth.doctor.id,
        )
    ):
        return

    raise AuthorizationError(
        "Cross-hospital access denied. You are not authorized for this hospital's record.",
        error_code="hospital_isolation_denied",
    )


def get_doctor_accessible_hospital_ids(
    db: Session, auth: AuthContext, analysis: AnalysisResult
) -> bool:
    """Helper returning bool without raising."""
    try:
        verify_analysis_access_for_doctor(db, auth, analysis)
        return True
    except AuthorizationError:
        return False


def doctor_is_affiliated_hospital_ids(auth: AuthContext) -> List[int]:
    return sorted(auth.authorized_hospital_ids)


def require_verified_doctor_if_enforced(
    request: Request,
    db: Session = Depends(get_db),
) -> Optional[AuthContext]:
    """Always enforce verified doctor auth when ``enforce_auth_on_mri_routes`` is True."""
    settings = _get_settings_from_request(request)
    if not settings.enforce_auth_on_mri_routes:
        return None
    auth = get_current_auth(request, db)
    return require_verified_doctor(auth)


def require_doctor_or_admin_if_enforced(
    request: Request,
    db: Session = Depends(get_db),
) -> Optional[AuthContext]:
    """Allow verified doctors or Super Admins (aggregate metrics only)."""
    settings = _get_settings_from_request(request)
    if not settings.enforce_auth_on_mri_routes:
        return None
    auth = get_current_auth(request, db)
    return require_doctor_or_admin(auth)
