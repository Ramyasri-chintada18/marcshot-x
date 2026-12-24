"""Pydantic request and response schemas for NeuroAssist AI API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.config import (
    DATASET_LEAKAGE_LIMITATION,
    HEATMAP_DISCLAIMER,
    JUDGE_DISCLAIMER,
    PREDICTION_DISCLAIMER,
    PROTOTYPE_REVIEW_NOTICE,
    SUMMARY_DISCLAIMER,
)

ReviewStatus = Literal["pending", "accepted", "rejected", "corrected"]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class ModuleStatus(BaseModel):
    available: bool
    detail: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    mock_mode: bool
    dataset_available: bool = False
    model_loaded: bool = False
    selected_model: Optional[str] = None
    model_version: str = "unconfigured"
    checkpoint_available: bool = False
    inference_available: bool = False
    gradcam_available: bool = False
    database: ModuleStatus
    model: ModuleStatus
    gradcam: ModuleStatus
    summary_generator: ModuleStatus
    llm_judge: ModuleStatus
    disclaimer: str = PREDICTION_DISCLAIMER


# ---------------------------------------------------------------------------
# Dataset & Images (NO ground-truth labels exposed here)
# ---------------------------------------------------------------------------

class ImageMetadataResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    image_id: str
    filename: str
    dataset_split: str
    file_url: str
    created_at: Optional[datetime] = None


class PaginatedImagesResponse(BaseModel):
    items: List[ImageMetadataResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    dataset_split: Optional[str] = None
    dataset_ready: bool
    notice: Optional[str] = None


class DatasetStatisticsResponse(BaseModel):
    total_images: int
    splits: Dict[str, int]
    manifest_sources: List[str]
    dataset_ready: bool
    limitation: str = DATASET_LEAKAGE_LIMITATION
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# Predictions & Analyses
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    image_id: str = Field(..., min_length=1, max_length=128, examples=["MRI_001"])
    patient_id: Optional[int] = Field(default=None)


class AnalyzeRequest(BaseModel):
    image_id: str = Field(..., min_length=1, max_length=128, examples=["MRI_001"])
    patient_id: Optional[int] = Field(default=None)
    include_heatmap: bool = Field(default=True)
    include_summary: bool = Field(default=True)
    include_evaluation: bool = Field(default=True)


class PredictionResponse(BaseModel):
    analysis_id: str
    image_id: str
    predicted_class: str
    prediction_score: float = Field(..., ge=0.0, le=1.0)
    tumor_score: float = Field(..., ge=0.0, le=1.0)
    flagged: bool
    class_scores: Dict[str, float]
    flagging_threshold: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    inference_time_ms: float
    heatmap_url: Optional[str] = None
    heatmap_disclaimer: Optional[str] = HEATMAP_DISCLAIMER
    review_status: ReviewStatus = "pending"
    disclaimer: str = PREDICTION_DISCLAIMER
    mock: bool = False
    created_at: datetime


# ---------------------------------------------------------------------------
# Summaries & LLM-as-Judge
# ---------------------------------------------------------------------------

class SummaryGenerateRequest(BaseModel):
    analysis_id: str = Field(..., min_length=1, max_length=64)


class SummaryResponse(BaseModel):
    summary_id: str
    analysis_id: str
    generated_summary: str
    model_name: str
    disclaimer: str = SUMMARY_DISCLAIMER
    mock: bool = False
    created_at: datetime


class SummaryEvaluateRequest(BaseModel):
    summary_id: str = Field(..., min_length=1, max_length=64)


class SummaryEvaluationResponse(BaseModel):
    evaluation_id: Optional[str] = None
    summary_id: Optional[str] = None
    accuracy: int = Field(..., ge=0, le=5)
    completeness: int = Field(..., ge=0, le=5)
    no_invented_findings: int = Field(..., ge=0, le=5)
    clarity: int = Field(..., ge=0, le=5)
    cautious_wording: int = Field(..., ge=0, le=5)
    total_score: int = Field(..., ge=0, le=25)
    max_score: int = 25
    unsupported_claims: List[str] = Field(default_factory=list)
    manual_review_required: bool = True
    factual_checks: Dict[str, Any] = Field(default_factory=dict)
    evaluator: str = "unspecified"
    disclaimer: str = JUDGE_DISCLAIMER
    mock: bool = False
    created_at: Optional[datetime] = None


class StageFailure(BaseModel):
    stage: str
    message: str


class AnalysisDetailResponse(BaseModel):
    analysis: PredictionResponse
    summary: Optional[SummaryResponse] = None
    evaluation: Optional[SummaryEvaluationResponse] = None
    reviews: List["ReviewResponse"] = Field(default_factory=list)
    stage_failures: List[StageFailure] = Field(default_factory=list)
    mock: bool = False


class PaginatedAnalysesResponse(BaseModel):
    items: List[PredictionResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


# ---------------------------------------------------------------------------
# Human Reviews
# ---------------------------------------------------------------------------

class ReviewCreateRequest(BaseModel):
    analysis_id: str = Field(..., min_length=1, max_length=64)
    review_status: Literal["accepted", "rejected", "corrected"]
    corrected_summary: Optional[str] = Field(default=None, max_length=4000)
    reviewer_comments: Optional[str] = Field(default=None, max_length=2000)


class ReviewResponse(BaseModel):
    review_id: str
    analysis_id: str
    original_summary: Optional[str] = None
    corrected_summary: Optional[str] = None
    reviewer_comments: Optional[str] = None
    review_status: ReviewStatus
    reviewed_at: datetime
    notice: str = PROTOTYPE_REVIEW_NOTICE


class PaginatedReviewsResponse(BaseModel):
    items: List[ReviewResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    notice: str = PROTOTYPE_REVIEW_NOTICE


# ---------------------------------------------------------------------------
# Evaluation & Dashboard
# ---------------------------------------------------------------------------

class ModelEvaluationResponse(BaseModel):
    available: bool
    classification_metrics: Optional[Dict[str, Any]] = None
    flagging_metrics: Optional[Dict[str, Any]] = None
    evaluated_images: Optional[int] = None
    confusion_matrix_url: Optional[str] = None
    limitation: str = DATASET_LEAKAGE_LIMITATION
    message: Optional[str] = None


class AverageSummaryScores(BaseModel):
    count: int
    accuracy: Optional[float] = None
    completeness: Optional[float] = None
    no_invented_findings: Optional[float] = None
    clarity: Optional[float] = None
    cautious_wording: Optional[float] = None
    total_score: Optional[float] = None
    max_score: int = 25


class SummaryEvaluationReportResponse(BaseModel):
    available: bool
    average_scores: AverageSummaryScores
    offline_summary_scores: Optional[Dict[str, Any]] = None
    recent_evaluations: List[SummaryEvaluationResponse] = Field(default_factory=list)
    includes_mock_records: bool = False
    disclaimer: str = JUDGE_DISCLAIMER


class DashboardStatisticsResponse(BaseModel):
    total_dataset_images: int
    total_analyzed_images: int
    total_flagged_images: int
    total_unflagged_images: int
    pending_reviews: int
    accepted_reviews: int
    rejected_reviews: int
    corrected_reviews: int
    prediction_distribution: Dict[str, int]
    model_evaluation_metrics: Optional[Dict[str, Any]] = None
    average_summary_scores: AverageSummaryScores
    recent_analyses: List[PredictionResponse]
    includes_mock_records: bool = False
    mock_mode: bool = False
    limitation: str = DATASET_LEAKAGE_LIMITATION
    prototype_notice: str = PROTOTYPE_REVIEW_NOTICE


AnalysisDetailResponse.model_rebuild()
