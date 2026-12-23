"""SQLAlchemy ORM models for NeuroAssist AI.

Tables:
- mri_images
- analysis_results
- ai_summaries
- summary_evaluations
- human_reviews
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.connection import Base


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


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
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    image: Mapped["MRIImage"] = relationship(back_populates="analyses")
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
    original_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    corrected_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewer_comments: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    review_status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    analysis: Mapped["AnalysisResult"] = relationship(back_populates="reviews")
