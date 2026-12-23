"""Authentication business logic: signup, login, refresh rotation, logout, reset."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.database.models import (
    AuthSession,
    Doctor,
    DoctorHospital,
    Hospital,
    PasswordResetToken,
    Patient,
    User,
)
from backend.services.hospital_service import get_hospital_by_id
from backend.services.user_service import (
    generate_doctor_code,
    generate_patient_code,
    serialize_user_safe,
)
from backend.utils.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    InvalidInputError,
)
from backend.utils.permissions import (
    get_authorized_hospital_ids_for_doctor,
    record_audit_log,
)
from backend.utils.security import (
    create_access_token,
    ensure_utc,
    generate_opaque_token,
    hash_password,
    hash_token,
    normalize_and_validate_email,
    utcnow,
    validate_password_strength,
    validate_phone,
    verify_password,
)

ALLOWED_SIGNUP_ROLES = {"doctor", "patient"}
ALLOWED_LOGIN_ROLES = {"doctor", "patient", "super_admin"}
ALLOWED_SPECIALIZATIONS = {
    "Radiologist",
    "Neurologist",
    "Neurosurgeon",
    "General Physician",
    "Other Specialist",
}


def signup_user(db: Session, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Register a new Doctor (pending verification) or Patient (auto ID)."""
    role = str(payload.get("role") or "").strip().lower()
    if role == "super_admin":
        raise AuthorizationError(
            "Super Admin accounts cannot be created through public signup.",
            error_code="admin_signup_forbidden",
        )
    if role not in ALLOWED_SIGNUP_ROLES:
        raise InvalidInputError("Register As role must be either 'doctor' or 'patient'.")

    if not payload.get("terms_accepted"):
        raise InvalidInputError(
            "You must agree to the terms of service and privacy policy."
        )

    full_name = str(payload.get("full_name") or "").strip()
    if len(full_name) < 2:
        raise InvalidInputError("Full name must be at least 2 characters.")

    email = normalize_and_validate_email(str(payload.get("email") or ""))
    phone = validate_phone(str(payload.get("phone") or ""))
    password = str(payload.get("password") or "")
    confirm_password = str(payload.get("confirm_password") or "")

    if password != confirm_password:
        raise InvalidInputError("Password and confirm password do not match.")
    validate_password_strength(password)

    existing_user = db.scalar(select(User).where(User.email == email))
    if existing_user:
        raise ConflictError(
            "An account with this email address is already registered.",
            error_code="duplicate_email",
        )

    user = User(
        full_name=full_name,
        email=email,
        phone=phone,
        password_hash=hash_password(password),
        role=role,
        is_active=True,
        email_verified=False,
        verification_status="pending" if role == "doctor" else "verified",
    )
    db.add(user)
    db.flush()

    doctor: Optional[Doctor] = None
    patient: Optional[Patient] = None
    audit_hospital_id: Optional[int] = None

    if role == "doctor":
        med_reg = str(payload.get("medical_registration_number") or "").strip().upper()
        reg_auth = str(payload.get("registration_authority") or "").strip()
        specialization = str(payload.get("specialization") or "").strip()
        qualification = str(payload.get("qualification") or "").strip()
        state = str(payload.get("state") or "").strip()
        city = str(payload.get("city") or "").strip()
        gender = str(payload.get("gender") or "").strip() or None
        exp_raw = payload.get("experience_years")

        if not med_reg:
            raise InvalidInputError("Medical registration number is required.")
        if not reg_auth:
            raise InvalidInputError("Medical registration authority is required.")
        if specialization not in ALLOWED_SPECIALIZATIONS:
            raise InvalidInputError(
                f"Specialization must be one of: {', '.join(sorted(ALLOWED_SPECIALIZATIONS))}."
            )
        if not qualification:
            raise InvalidInputError("Professional qualification is required.")
        if not state or not city:
            raise InvalidInputError("State and city are required for doctors.")
        try:
            experience_years = int(exp_raw if exp_raw is not None else -1)
        except (TypeError, ValueError) as exc:
            raise InvalidInputError("Years of experience must be a valid integer.") from exc
        if experience_years < 0 or experience_years > 80:
            raise InvalidInputError("Years of experience must be between 0 and 80.")

        dup_reg = db.scalar(
            select(Doctor).where(Doctor.medical_registration_number == med_reg)
        )
        if dup_reg:
            db.rollback()
            raise ConflictError(
                f"Medical registration number '{med_reg}' is already registered.",
                error_code="duplicate_medical_registration",
            )

        hospital_id = payload.get("hospital_id")
        typed_hospital_name = str(payload.get("hospital_name") or "").strip() or None
        typed_hospital_address = str(payload.get("hospital_address") or "").strip() or None

        if hospital_id is not None:
            hospital = get_hospital_by_id(db, int(hospital_id))
            if not hospital.is_active:
                db.rollback()
                raise InvalidInputError("Selected hospital is inactive.")
            audit_hospital_id = hospital.id
            if not typed_hospital_name:
                typed_hospital_name = hospital.hospital_name
            if not typed_hospital_address:
                typed_hospital_address = hospital.address
        elif typed_hospital_name:
            # Try case-insensitive match with an existing hospital first
            from sqlalchemy import func
            matched = db.scalar(
                select(Hospital).where(
                    func.lower(Hospital.hospital_name) == typed_hospital_name.lower()
                )
            )
            if matched:
                audit_hospital_id = matched.id
            else:
                # Register typed hospital as pending for Super Admin approval
                import uuid
                from backend.services.hospital_service import generate_hospital_code
                new_hosp = Hospital(
                    hospital_code=generate_hospital_code(db),
                    hospital_name=typed_hospital_name,
                    registration_number=f"REQ-{uuid.uuid4().hex[:10].upper()}",
                    hospital_type="Multispeciality Hospital",
                    address=typed_hospital_address or f"{city}, {state}",
                    city=city,
                    state=state,
                    pin_code="000000",
                    phone=phone,
                    email=email,
                    verification_status="pending",
                    is_active=True,
                    is_demo=False,
                )
                db.add(new_hosp)
                db.flush()
                audit_hospital_id = new_hosp.id

        doctor = Doctor(
            user_id=user.id,
            doctor_id=generate_doctor_code(db),
            medical_registration_number=med_reg,
            registration_authority=reg_auth,
            specialization=specialization,
            qualification=qualification,
            experience_years=experience_years,
            gender=gender,
            state=state,
            city=city,
            hospital_name=typed_hospital_name,
            hospital_address=typed_hospital_address,
            verification_status="pending",
        )
        db.add(doctor)
        db.flush()

        if audit_hospital_id is not None:
            affiliation = DoctorHospital(
                doctor_id=doctor.id,
                hospital_id=audit_hospital_id,
                affiliation_status="pending",
            )
            db.add(affiliation)

    else:  # patient
        dob_raw = payload.get("date_of_birth")
        if isinstance(dob_raw, date):
            dob = dob_raw
        else:
            try:
                dob = date.fromisoformat(str(dob_raw or "").strip())
            except ValueError as exc:
                db.rollback()
                raise InvalidInputError(
                    "Date of birth is required in YYYY-MM-DD format."
                ) from exc
        if dob >= date.today():
            db.rollback()
            raise InvalidInputError("Date of birth must be in the past.")

        state = str(payload.get("state") or "").strip()
        city = str(payload.get("city") or "").strip()
        gender = str(payload.get("gender") or "").strip() or None
        if not state or not city:
            db.rollback()
            raise InvalidInputError("State and city are required.")

        pref_hospital_id = payload.get("preferred_hospital_id")
        typed_hospital_name = str(payload.get("hospital_name") or "").strip() or None
        typed_hospital_address = str(payload.get("hospital_address") or "").strip() or None

        if pref_hospital_id is not None:
            hospital = get_hospital_by_id(db, int(pref_hospital_id))
            if hospital.verification_status != "verified" or not hospital.is_active:
                db.rollback()
                raise InvalidInputError(
                    "Preferred hospital must be a verified active hospital."
                )
            audit_hospital_id = hospital.id
            if not typed_hospital_name:
                typed_hospital_name = hospital.hospital_name
            if not typed_hospital_address:
                typed_hospital_address = hospital.address
        elif typed_hospital_name:
            from sqlalchemy import func
            matched = db.scalar(
                select(Hospital).where(
                    func.lower(Hospital.hospital_name) == typed_hospital_name.lower(),
                    Hospital.verification_status == "verified",
                    Hospital.is_active.is_(True),
                )
            )
            if matched:
                audit_hospital_id = matched.id

        patient = Patient(
            user_id=user.id,
            patient_id=generate_patient_code(db),
            date_of_birth=dob,
            gender=gender,
            city=city,
            state=state,
            preferred_hospital_id=audit_hospital_id,
            hospital_name=typed_hospital_name,
            hospital_address=typed_hospital_address,
        )
        db.add(patient)
        db.flush()

    db.commit()
    db.refresh(user)

    record_audit_log(
        db,
        action="user_signup",
        resource_type="user",
        resource_id=str(user.id),
        user_id=user.id,
        hospital_id=audit_hospital_id,
        details={
            "role": role,
            "verification_status": user.verification_status,
            "patient_id": patient.patient_id if patient else None,
            "doctor_id": doctor.doctor_id if doctor else None,
        },
    )

    msg = (
        "Doctor account created with pending verification. "
        "A Super Admin must verify your credentials and hospital affiliation before clinical access."
        if role == "doctor"
        else f"Patient account created successfully! Your Patient ID is {patient.patient_id}."
    )

    return {
        "message": msg,
        "user": serialize_user_safe(user, doctor=doctor, patient=patient, db=db),
    }


def _issue_session_tokens(
    db: Session,
    *,
    settings: Settings,
    user: User,
    active_hospital_id: Optional[int],
    remember_me: bool,
) -> Tuple[str, int, str, str, int, AuthSession]:
    """Create a persistent AuthSession row and mint access + refresh + CSRF tokens."""
    refresh_token = generate_opaque_token(48)
    csrf_token = generate_opaque_token(24)
    ttl_days = settings.refresh_token_expire_days if remember_me else 1
    refresh_expires_at = utcnow() + timedelta(days=ttl_days)
    refresh_max_age = ttl_days * 24 * 60 * 60

    session = AuthSession(
        user_id=user.id,
        refresh_token_hash=hash_token(refresh_token),
        active_hospital_id=active_hospital_id,
        remember_me=bool(remember_me),
        expires_at=refresh_expires_at,
    )
    db.add(session)
    db.flush()

    access_token, access_expires_in = create_access_token(
        settings=settings,
        user_id=user.id,
        role=user.role,
        session_id=session.id,
        hospital_id=active_hospital_id,
    )
    user.last_login = utcnow()
    db.commit()
    db.refresh(session)
    return access_token, access_expires_in, refresh_token, csrf_token, refresh_max_age, session


def login_user(
    db: Session,
    *,
    settings: Settings,
    role: str,
    email: str,
    password: str,
    hospital_id: Optional[int] = None,
    hospital_name: Optional[str] = None,
    hospital_address: Optional[str] = None,
    remember_me: bool = False,
) -> Dict[str, Any]:
    """Authenticate a user with strict role & hospital authorization verification."""
    selected_role = (role or "").strip().lower()
    if selected_role not in ALLOWED_LOGIN_ROLES:
        raise InvalidInputError(
            "Login As role must be 'doctor', 'patient', or 'super_admin'."
        )

    raw_identifier = (email or "").strip()
    if not raw_identifier:
        raise InvalidInputError("Email address or mobile number is required.")

    user: Optional[User] = None
    audit_identifier = raw_identifier.lower()

    if "@" in raw_identifier:
        norm_email = normalize_and_validate_email(raw_identifier)
        audit_identifier = norm_email
        user = db.scalar(select(User).where(User.email == norm_email))
    elif selected_role == "patient":
        # Allow patients to log in using registered mobile number (digits match)
        import re
        input_digits = re.sub(r"\D", "", raw_identifier)
        if len(input_digits) < 7:
            raise InvalidInputError("Enter a valid email address or mobile number.")
        candidates = db.scalars(
            select(User).where(User.role == "patient")
        ).all()
        for cand in candidates:
            cand_digits = re.sub(r"\D", "", cand.phone or "")
            if cand_digits and (
                cand_digits == input_digits
                or (len(input_digits) == 10 and cand_digits.endswith(input_digits))
                or (len(cand_digits) == 10 and input_digits.endswith(cand_digits))
            ):
                user = cand
                break
    else:
        raise InvalidInputError("Please enter a valid registered email address.")

    # Constant-style error to prevent account enumeration
    if not user or not verify_password(password, user.password_hash):
        record_audit_log(
            db,
            action="login_failed",
            resource_type="auth",
            details={"identifier": audit_identifier, "selected_role": selected_role},
        )
        raise AuthenticationError(
            "Invalid credentials.", error_code="invalid_credentials"
        )

    if not user.is_active:
        raise AuthorizationError(
            "Your account has been deactivated. Contact the platform administrator.",
            error_code="account_inactive",
        )

    # Never trust frontend dropdown to grant privileges
    if user.role != selected_role:
        record_audit_log(
            db,
            action="login_role_mismatch",
            resource_type="auth",
            user_id=user.id,
            details={"selected_role": selected_role, "actual_role": user.role},
        )
        raise AuthorizationError(
            "Selected role does not match this account.",
            error_code="role_mismatch",
        )

    active_hospital_id: Optional[int] = None
    doctor: Optional[Doctor] = None
    patient: Optional[Patient] = None

    if user.role == "doctor":
        doctor = db.scalar(select(Doctor).where(Doctor.user_id == user.id))
        if not doctor:
            raise AuthorizationError("Doctor profile not found.", error_code="profile_missing")

        authorized_ids = get_authorized_hospital_ids_for_doctor(db, doctor)
        typed_h_name = (hospital_name or "").strip().lower()
        if hospital_id is not None:
            hospital = get_hospital_by_id(db, int(hospital_id))
            if hospital.verification_status != "verified" or not hospital.is_active:
                raise AuthorizationError(
                    "Selected hospital is not verified or active for clinical login.",
                    error_code="hospital_unverified",
                )
            if (
                user.verification_status == "verified"
                and doctor.verification_status == "verified"
                and hospital.id not in authorized_ids
            ):
                raise AuthorizationError(
                    "You are not authorized to access the selected hospital.",
                    error_code="hospital_access_denied",
                )
            if hospital.id in authorized_ids:
                active_hospital_id = hospital.id
        elif typed_h_name:
            # Match typed hospital name against authorized hospitals
            matched_id = None
            for hid in authorized_ids:
                h_obj = db.get(Hospital, hid)
                if h_obj and typed_h_name in h_obj.hospital_name.lower():
                    matched_id = hid
                    break
            if (
                user.verification_status == "verified"
                and doctor.verification_status == "verified"
                and matched_id is None
            ):
                raise AuthorizationError(
                    "You are not authorized to access the entered hospital.",
                    error_code="hospital_access_denied",
                )
            active_hospital_id = matched_id
        elif len(authorized_ids) == 1:
            active_hospital_id = next(iter(authorized_ids))

        # Allow unverified doctors to sign in ONLY to view their pending status dashboard
        # (clinical endpoints strictly reject them with 403).

    elif user.role == "patient":
        patient = db.scalar(select(Patient).where(Patient.user_id == user.id))
        if hospital_id is not None:
            hospital = get_hospital_by_id(db, int(hospital_id))
            if hospital.verification_status != "verified" or not hospital.is_active:
                raise InvalidInputError("Selected hospital is not available.")
            active_hospital_id = hospital.id

    elif user.role == "super_admin":
        active_hospital_id = None

    (
        access_token,
        expires_in,
        refresh_token,
        csrf_token,
        refresh_max_age,
        _session,
    ) = _issue_session_tokens(
        db,
        settings=settings,
        user=user,
        active_hospital_id=active_hospital_id,
        remember_me=remember_me,
    )

    record_audit_log(
        db,
        action="login_success",
        resource_type="auth",
        user_id=user.id,
        hospital_id=active_hospital_id,
        details={"role": user.role, "remember_me": remember_me},
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "refresh_token": refresh_token,
        "csrf_token": csrf_token,
        "refresh_max_age": refresh_max_age,
        "user": serialize_user_safe(
            user,
            doctor=doctor,
            patient=patient,
            active_hospital_id=active_hospital_id,
            db=db,
        ),
    }


def refresh_user_session(
    db: Session, *, settings: Settings, refresh_token: str
) -> Dict[str, Any]:
    """Rotate refresh token and issue a fresh short-lived access token."""
    if not refresh_token:
        raise AuthenticationError("Refresh token missing.", error_code="missing_refresh_token")

    token_hash = hash_token(refresh_token)
    session = db.scalar(
        select(AuthSession).where(AuthSession.refresh_token_hash == token_hash)
    )
    if (
        not session
        or session.revoked_at is not None
        or ensure_utc(session.expires_at) <= utcnow()
    ):
        raise AuthenticationError(
            "Refresh session is invalid or expired.", error_code="session_invalid"
        )

    user = db.get(User, session.user_id)
    if not user or not user.is_active:
        session.revoked_at = utcnow()
        db.commit()
        raise AuthenticationError("Account is inactive.", error_code="account_inactive")

    # Rotate refresh token on every use
    new_refresh = generate_opaque_token(48)
    new_csrf = generate_opaque_token(24)
    ttl_days = settings.refresh_token_expire_days if session.remember_me else 1
    session.refresh_token_hash = hash_token(new_refresh)
    session.expires_at = utcnow() + timedelta(days=ttl_days)

    active_hospital_id = session.active_hospital_id
    if user.role == "doctor":
        doc = db.scalar(select(Doctor).where(Doctor.user_id == user.id))
        if doc:
            allowed = get_authorized_hospital_ids_for_doctor(db, doc)
            if active_hospital_id not in allowed:
                active_hospital_id = None
                session.active_hospital_id = None

    db.commit()
    db.refresh(session)

    access_token, expires_in = create_access_token(
        settings=settings,
        user_id=user.id,
        role=user.role,
        session_id=session.id,
        hospital_id=active_hospital_id,
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "refresh_token": new_refresh,
        "csrf_token": new_csrf,
        "refresh_max_age": ttl_days * 24 * 60 * 60,
        "user": serialize_user_safe(
            user, active_hospital_id=active_hospital_id, db=db
        ),
    }


def logout_user_session(
    db: Session,
    *,
    refresh_token: Optional[str] = None,
    session_id: Optional[int] = None,
    user_id: Optional[int] = None,
) -> None:
    """Revoke server-side session record."""
    session: Optional[AuthSession] = None
    if refresh_token:
        session = db.scalar(
            select(AuthSession).where(
                AuthSession.refresh_token_hash == hash_token(refresh_token)
            )
        )
    if not session and session_id is not None:
        session = db.get(AuthSession, session_id)
    if session and session.revoked_at is None:
        session.revoked_at = utcnow()
        db.commit()
        record_audit_log(
            db,
            action="logout",
            resource_type="auth",
            user_id=session.user_id,
            hospital_id=session.active_hospital_id,
        )
    elif user_id is not None:
        record_audit_log(
            db,
            action="logout",
            resource_type="auth",
            user_id=user_id,
        )


def switch_active_hospital(
    db: Session,
    *,
    settings: Settings,
    session: AuthSession,
    user: User,
    hospital_id: Optional[int],
) -> Dict[str, Any]:
    """Allow doctors with multiple affiliations (or patients) to switch active hospital."""
    new_hospital_id: Optional[int] = None

    if user.role == "super_admin":
        raise AuthorizationError(
            "Super Admin operates globally without selecting a single hospital."
        )

    if user.role == "doctor":
        if hospital_id is None:
            raise InvalidInputError("hospital_id is required for doctors.")
        doctor = db.scalar(select(Doctor).where(Doctor.user_id == user.id))
        if not doctor or user.verification_status != "verified" or doctor.verification_status != "verified":
            raise AuthorizationError(
                "Doctor account must be verified before switching hospitals.",
                error_code="doctor_unverified",
            )
        allowed = get_authorized_hospital_ids_for_doctor(db, doctor)
        if int(hospital_id) not in allowed:
            raise AuthorizationError(
                "You do not have an approved affiliation with the selected hospital.",
                error_code="hospital_access_denied",
            )
        new_hospital_id = int(hospital_id)

    elif user.role == "patient":
        if hospital_id is not None:
            hospital = get_hospital_by_id(db, int(hospital_id))
            if hospital.verification_status != "verified" or not hospital.is_active:
                raise InvalidInputError("Selected hospital is not available.")
            new_hospital_id = hospital.id

    session.active_hospital_id = new_hospital_id
    db.commit()
    db.refresh(session)

    access_token, expires_in = create_access_token(
        settings=settings,
        user_id=user.id,
        role=user.role,
        session_id=session.id,
        hospital_id=new_hospital_id,
    )
    record_audit_log(
        db,
        action="switch_hospital",
        resource_type="auth",
        user_id=user.id,
        hospital_id=new_hospital_id,
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": serialize_user_safe(
            user, active_hospital_id=new_hospital_id, db=db
        ),
    }


def create_password_reset_request(
    db: Session, *, settings: Settings, email: str
) -> Dict[str, Any]:
    """Generate a one-time hashed password reset token if the email exists.

    In non-production development mode, returns ``dev_reset_token`` clearly labeled
    so local testing works without an SMTP server.
    """
    norm_email = normalize_and_validate_email(email)
    user = db.scalar(select(User).where(User.email == norm_email))
    response: Dict[str, Any] = {
        "message": (
            "If an account exists for that email address, "
            "a password reset instruction has been generated."
        )
    }
    if user and user.is_active:
        raw_token = generate_opaque_token(32)
        reset_row = PasswordResetToken(
            user_id=user.id,
            token_hash=hash_token(raw_token),
            expires_at=utcnow() + timedelta(minutes=settings.password_reset_expire_minutes),
        )
        db.add(reset_row)
        db.commit()
        record_audit_log(
            db,
            action="password_reset_requested",
            resource_type="auth",
            user_id=user.id,
        )
        if settings.app_env.lower() != "production":
            response["dev_reset_token"] = raw_token
    return response


def reset_password_with_token(
    db: Session,
    *,
    token: str,
    new_password: str,
    confirm_password: str,
) -> Dict[str, Any]:
    if new_password != confirm_password:
        raise InvalidInputError("New password and confirm password do not match.")
    validate_password_strength(new_password)

    row = db.scalar(
        select(PasswordResetToken).where(
            PasswordResetToken.token_hash == hash_token(token.strip())
        )
    )
    if not row or row.used_at is not None or ensure_utc(row.expires_at) <= utcnow():
        raise InvalidInputError("Password reset token is invalid or has expired.")

    user = db.get(User, row.user_id)
    if not user:
        raise InvalidInputError("Associated user account was not found.")

    user.password_hash = hash_password(new_password)
    row.used_at = utcnow()
    # Revoke all active sessions after password reset
    sessions = db.scalars(
        select(AuthSession).where(
            AuthSession.user_id == user.id, AuthSession.revoked_at.is_(None)
        )
    ).all()
    now = utcnow()
    for s in sessions:
        s.revoked_at = now

    db.commit()
    record_audit_log(
        db,
        action="password_reset_completed",
        resource_type="auth",
        user_id=user.id,
    )
    return {"message": "Password reset successfully. Please log in with your new password."}
