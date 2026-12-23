"""Authentication routes under /api/v1/auth."""

from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.database.connection import get_db
from backend.routes import get_app_settings
from backend.services.auth_service import (
    create_password_reset_request,
    login_user,
    logout_user_session,
    refresh_user_session,
    reset_password_with_token,
    signup_user,
    switch_active_hospital,
)
from backend.services.user_service import serialize_user_safe
from backend.utils.permissions import AuthContext, get_current_auth
from backend.utils.security import (
    clear_auth_cookies,
    set_auth_cookies,
    verify_csrf_double_submit,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


class SignupRequest(BaseModel):
    role: str = Field(..., examples=["doctor", "patient"])
    full_name: str = Field(..., min_length=2, max_length=180)
    email: str = Field(..., min_length=5, max_length=255)
    phone: str = Field(..., min_length=7, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)
    gender: Optional[str] = Field(default=None, max_length=32)
    state: Optional[str] = Field(default=None, max_length=100)
    city: Optional[str] = Field(default=None, max_length=100)
    terms_accepted: bool = Field(default=False)

    # Doctor fields
    medical_registration_number: Optional[str] = Field(default=None, max_length=120)
    registration_authority: Optional[str] = Field(default=None, max_length=200)
    specialization: Optional[str] = Field(default=None, max_length=100)
    hospital_id: Optional[int] = Field(default=None)
    hospital_name: Optional[str] = Field(default=None, max_length=200)
    hospital_address: Optional[str] = Field(default=None, max_length=500)
    qualification: Optional[str] = Field(default=None, max_length=200)
    experience_years: Optional[int] = Field(default=None, ge=0, le=80)

    # Patient fields
    date_of_birth: Optional[date] = Field(default=None)
    preferred_hospital_id: Optional[int] = Field(default=None)


class LoginRequest(BaseModel):
    role: str = Field(..., examples=["doctor", "patient", "super_admin"])
    email: Optional[str] = Field(default=None, max_length=255)
    identifier: Optional[str] = Field(default=None, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)
    hospital_id: Optional[int] = Field(default=None)
    hospital_name: Optional[str] = Field(default=None, max_length=200)
    hospital_address: Optional[str] = Field(default=None, max_length=500)
    remember_me: bool = Field(default=False)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=255)


class ResetPasswordRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)


class SwitchHospitalRequest(BaseModel):
    hospital_id: Optional[int] = Field(default=None)


@router.post("/signup", status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest, db: Session = Depends(get_db)):
    """Public registration for Doctor and Patient roles only."""
    return signup_user(db, payload.model_dump())


@router.post("/login")
def login(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    """Authenticate Doctor, Patient, or Super Admin and set HttpOnly refresh cookie."""
    result = login_user(
        db,
        settings=settings,
        role=payload.role,
        email=payload.identifier or payload.email or "",
        password=payload.password,
        hospital_id=payload.hospital_id,
        hospital_name=payload.hospital_name,
        hospital_address=payload.hospital_address,
        remember_me=payload.remember_me,
    )
    set_auth_cookies(
        response,
        settings=settings,
        refresh_token=result["refresh_token"],
        csrf_token=result["csrf_token"],
        max_age_seconds=result["refresh_max_age"],
    )
    return {
        "access_token": result["access_token"],
        "token_type": result["token_type"],
        "expires_in": result["expires_in"],
        "csrf_token": result["csrf_token"],
        "user": result["user"],
    }


@router.post("/refresh")
def refresh_token(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    """Rotate refresh cookie and issue a fresh access JWT."""
    verify_csrf_double_submit(request, settings)
    cookie_token = request.cookies.get(settings.refresh_cookie_name, "")
    result = refresh_user_session(db, settings=settings, refresh_token=cookie_token)
    set_auth_cookies(
        response,
        settings=settings,
        refresh_token=result["refresh_token"],
        csrf_token=result["csrf_token"],
        max_age_seconds=result["refresh_max_age"],
    )
    return {
        "access_token": result["access_token"],
        "token_type": result["token_type"],
        "expires_in": result["expires_in"],
        "csrf_token": result["csrf_token"],
        "user": result["user"],
    }


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    """Revoke server-side session and clear HttpOnly auth cookies."""
    cookie_token = request.cookies.get(settings.refresh_cookie_name)
    logout_user_session(db, refresh_token=cookie_token)
    clear_auth_cookies(response, settings=settings)
    return {"message": "Logged out successfully."}


@router.get("/me")
def get_me(
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
):
    """Return authenticated user profile, role metadata, and active hospital."""
    return {
        "user": serialize_user_safe(
            auth.user,
            doctor=auth.doctor,
            patient=auth.patient,
            active_hospital_id=auth.active_hospital_id,
            db=db,
        )
    }


@router.post("/switch-hospital")
def switch_hospital(
    payload: SwitchHospitalRequest,
    auth: AuthContext = Depends(get_current_auth),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    """Switch active hospital context after verifying authorization."""
    return switch_active_hospital(
        db,
        settings=settings,
        session=auth.session,
        user=auth.user,
        hospital_id=payload.hospital_id,
    )


@router.post("/forgot-password")
def forgot_password(
    payload: ForgotPasswordRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
):
    """Request a password reset token."""
    return create_password_reset_request(db, settings=settings, email=payload.email)


@router.post("/reset-password")
def reset_password(
    payload: ResetPasswordRequest,
    db: Session = Depends(get_db),
):
    """Complete password reset using a valid one-time token."""
    return reset_password_with_token(
        db,
        token=payload.token,
        new_password=payload.new_password,
        confirm_password=payload.confirm_password,
    )
