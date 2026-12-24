"""SQLAlchemy ORM models for NeuroAssist AI.

Existing clinical/AI tables (preserved intact):
- mri_images
- analysis_results
- ai_summaries
- summary_evaluations
- human_reviews

Multi-hospital authentication & authorization tables:
- hospitals
- users
- doctors
- patients
- doctor_hospitals
- patient_consents
- audit_logs
- auth_sessions
- password_reset_tokens
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.connection import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Existing MRI / AI tables (extended with nullable multi-hospital foreign keys)
# ---------------------------------------------------------------------------

class MRIImage(Base):
    """Dataset brain MRI image metadata (no ground-truth label stored here)."""

    __tablename__ = "mri_images"

    image_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    dataset_split: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    analyses: Mapped[List["AnalysisResult"]] = relationship(
        back_populates="image",
        cascade="all, delete-orphan",
    )


class AnalysisResult(Base):
    """Deep learning inference result and optional Grad-CAM heatmap metadata."""

    __tablename__ = "analysis_results"

    analysis_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    image_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("mri_images.image_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    patient_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("patients.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    doctor_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("doctors.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    predicted_class: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    prediction_score: Mapped[float] = mapped_column(Float, nullable=False)
    tumor_score: Mapped[float] = mapped_column(Float, nullable=False)
    flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, index=True)
    class_scores: Mapped[Dict[str, float]] = mapped_column(JSON, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    heatmap_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    inference_time: Mapped[float] = mapped_column(Float, nullable=False)
    is_mock: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    review_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )
    workflow_status: Mapped[str] = mapped_column(
        String(64), default="MRI_SUBMITTED", nullable=False, index=True
    )
    re_review_required: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    image: Mapped["MRIImage"] = relationship(back_populates="analyses")
    hospital: Mapped[Optional["Hospital"]] = relationship(back_populates="analyses")
    patient: Mapped[Optional["Patient"]] = relationship(back_populates="analyses")
    doctor: Mapped[Optional["Doctor"]] = relationship(back_populates="analyses")
    summaries: Mapped[List["AISummary"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="AISummary.created_at.desc()",
    )
    reviews: Mapped[List["HumanReview"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="HumanReview.reviewed_at.desc()",
    )


class AISummary(Base):
    """Preliminary AI-generated clinical review summary linked to an analysis."""

    __tablename__ = "ai_summaries"

    summary_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analysis_results.analysis_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    generated_summary: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    summary_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    output_source: Mapped[str] = mapped_column(String(32), default="MOCK", nullable=False)
    generation_status: Mapped[str] = mapped_column(
        String(32), default="completed", nullable=False
    )
    processing_duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    request_ref: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_mock: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    analysis: Mapped["AnalysisResult"] = relationship(back_populates="summaries")
    evaluations: Mapped[List["SummaryEvaluation"]] = relationship(
        back_populates="summary",
        cascade="all, delete-orphan",
        order_by="SummaryEvaluation.created_at.desc()",
    )


class SummaryEvaluation(Base):
    """LLM-as-Judge and factual consistency evaluation for an AI summary."""

    __tablename__ = "summary_evaluations"

    evaluation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    summary_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("ai_summaries.summary_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    accuracy_score: Mapped[int] = mapped_column(Integer, nullable=False)
    completeness_score: Mapped[int] = mapped_column(Integer, nullable=False)
    no_invented_findings_score: Mapped[int] = mapped_column(Integer, nullable=False)
    clarity_score: Mapped[int] = mapped_column(Integer, nullable=False)
    cautious_wording_score: Mapped[int] = mapped_column(Integer, nullable=False)
    total_score: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluation_details: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    judge_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    judge_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    evaluation_explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    factual_errors: Mapped[Optional[List[str]]] = mapped_column(JSON, nullable=True)
    hallucination_warnings: Mapped[Optional[List[str]]] = mapped_column(JSON, nullable=True)
    quality_gate_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    is_mock: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    summary: Mapped["AISummary"] = relationship(back_populates="evaluations")


class HumanReview(Base):
    """Radiologist / human reviewer decision preserving the original AI summary."""

    __tablename__ = "human_reviews"

    review_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analysis_results.analysis_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reviewer_user_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    original_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    corrected_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewer_comments: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    evaluation_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    observations: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    impression: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recommendations: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    follow_up_instructions: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    approved_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    review_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    analysis: Mapped["AnalysisResult"] = relationship(back_populates="reviews")


class PublishedReport(Base):
    """Radiologist-approved final patient-facing report stored separately from AI drafts."""

    __tablename__ = "published_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analysis_results.analysis_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    patient_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("patients.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    approving_doctor_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("doctors.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    approved_report_content: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    report_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    report_source: Mapped[str] = mapped_column(String(64), nullable=False)
    provenance: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )


# ---------------------------------------------------------------------------
# Multi-hospital authentication & authorization tables
# ---------------------------------------------------------------------------

class Hospital(Base):
    """Participating or pending-verification hospital / diagnostic center."""

    __tablename__ = "hospitals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    hospital_code: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True
    )
    hospital_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    registration_number: Mapped[str] = mapped_column(
        String(120), unique=True, nullable=False
    )
    hospital_type: Mapped[str] = mapped_column(String(64), nullable=False)
    address: Mapped[str] = mapped_column(Text, nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    state: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    pin_code: Mapped[str] = mapped_column(String(20), nullable=False)
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    doctor_affiliations: Mapped[List["DoctorHospital"]] = relationship(
        back_populates="hospital",
        cascade="all, delete-orphan",
    )
    analyses: Mapped[List["AnalysisResult"]] = relationship(back_populates="hospital")
    consents: Mapped[List["PatientConsent"]] = relationship(back_populates="hospital")


class User(Base):
    """Core user account table (never expose password_hash in responses)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(180), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )
    phone: Mapped[str] = mapped_column(String(32), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    email_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
    last_login: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    doctor_profile: Mapped[Optional["Doctor"]] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    patient_profile: Mapped[Optional["Patient"]] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    sessions: Mapped[List["AuthSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    reset_tokens: Mapped[List["PasswordResetToken"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Doctor(Base):
    """Doctor professional profile linked 1:1 to a User record."""

    __tablename__ = "doctors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    doctor_id: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True
    )
    medical_registration_number: Mapped[str] = mapped_column(
        String(120), unique=True, nullable=False
    )
    registration_authority: Mapped[str] = mapped_column(String(200), nullable=False)
    specialization: Mapped[str] = mapped_column(String(100), nullable=False)
    qualification: Mapped[str] = mapped_column(String(200), nullable=False)
    experience_years: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    gender: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    state: Mapped[str] = mapped_column(String(100), nullable=False)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    hospital_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    hospital_address: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    verification_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )

    user: Mapped["User"] = relationship(back_populates="doctor_profile")
    affiliations: Mapped[List["DoctorHospital"]] = relationship(
        back_populates="doctor",
        cascade="all, delete-orphan",
    )
    analyses: Mapped[List["AnalysisResult"]] = relationship(back_populates="doctor")
    consents: Mapped[List["PatientConsent"]] = relationship(back_populates="doctor")


class Patient(Base):
    """Patient profile linked 1:1 to a User record."""

    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    patient_id: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True
    )
    date_of_birth: Mapped[date] = mapped_column(Date, nullable=False)
    gender: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    city: Mapped[str] = mapped_column(String(100), nullable=False)
    state: Mapped[str] = mapped_column(String(100), nullable=False)
    preferred_hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    hospital_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    hospital_address: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    user: Mapped["User"] = relationship(back_populates="patient_profile")
    preferred_hospital: Mapped[Optional["Hospital"]] = relationship(
        foreign_keys=[preferred_hospital_id]
    )
    analyses: Mapped[List["AnalysisResult"]] = relationship(back_populates="patient")
    consents: Mapped[List["PatientConsent"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
    )
    uploads: Mapped[List["PatientUpload"]] = relationship(
        back_populates="patient",
        cascade="all, delete-orphan",
        order_by="PatientUpload.uploaded_at.desc()",
    )


class PatientUpload(Base):
    """Patient-uploaded MRI scan images or past medical report documents."""

    __tablename__ = "patient_uploads"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("patients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    upload_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(512), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    analysis_status: Mapped[str] = mapped_column(
        String(32), default="not_analyzed", nullable=False
    )
    predicted_class: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    confidence_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tumor_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    flagged: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    class_scores: Mapped[Optional[Dict[str, float]]] = mapped_column(JSON, nullable=True)
    ai_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_mock: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    heatmap_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    analysis_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("analysis_results.analysis_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    sent_to_hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    analyzed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    patient: Mapped["Patient"] = relationship(back_populates="uploads")


class DoctorHospital(Base):
    """Many-to-many doctor <-> hospital affiliation table."""

    __tablename__ = "doctor_hospitals"
    __table_args__ = (
        UniqueConstraint("doctor_id", "hospital_id", name="uq_doctor_hospital"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doctor_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("doctors.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    hospital_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    affiliation_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    doctor: Mapped["Doctor"] = relationship(back_populates="affiliations")
    hospital: Mapped["Hospital"] = relationship(back_populates="doctor_affiliations")


class PatientConsent(Base):
    """Patient-granted consent for cross-hospital or doctor access."""

    __tablename__ = "patient_consents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    patient_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("patients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    doctor_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("doctors.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    hospital_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    consent_status: Mapped[str] = mapped_column(
        String(32), default="active", nullable=False, index=True
    )
    granted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    patient: Mapped["Patient"] = relationship(back_populates="consents")
    doctor: Mapped[Optional["Doctor"]] = relationship(back_populates="consents")
    hospital: Mapped["Hospital"] = relationship(back_populates="consents")


class AuditLog(Base):
    """Immutable audit log of sensitive authentication and clinical actions."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    resource_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    details: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )


class AuthSession(Base):
    """Server-side authentication session storing only hashed refresh tokens."""

    __tablename__ = "auth_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    refresh_token_hash: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    active_hospital_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("hospitals.id", ondelete="SET NULL"),
        nullable=True,
    )
    remember_me: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="sessions")


class PasswordResetToken(Base):
    """One-time hashed password reset token with expiration."""

    __tablename__ = "password_reset_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    token_hash: Mapped[str] = mapped_column(
        String(128), unique=True, nullable=False, index=True
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="reset_tokens")
