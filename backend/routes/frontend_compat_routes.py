"""Frontend-compatible ``/api`` adapter routes for Member 5's React client.

These routes sit alongside the canonical ``/api/v1`` API without removing or
altering any ``/api/v1`` endpoints. They translate existing backend database
records and real evaluation artifacts into the exact JSON shapes expected by
``frontend/src/services/api.js``:

- ``GET   /api/scans``
- ``GET   /api/scans/{scan_id}``
- ``PATCH /api/scans/{scan_id}/review``
- ``GET   /api/evaluation``

Safety & honesty guarantees:
- Never fabricates patient names, patient IDs, modalities, or evaluation scores.
- Always preserves ``original_summary`` in ``human_reviews`` when a reviewer
  edits the summary.
- Exposes ``mock`` flags and radiologist-verification disclaimers explicitly.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.config import (
    DATASET_LEAKAGE_LIMITATION,
    HEATMAP_DISCLAIMER,
    PREDICTION_DISCLAIMER,
    PROTOTYPE_REVIEW_NOTICE,
    Settings,
)
from backend.database import crud
from backend.database.connection import get_db
from backend.database.models import AnalysisResult, Patient, User
from backend.routes import (
    get_app_settings,
    get_evaluation_service,
    get_review_service,
)
from backend.services.evaluation_service import EvaluationService
from backend.services.review_service import ReviewService
from backend.utils.exceptions import ResourceNotFoundError
from backend.utils.permissions import (
    AuthContext,
    record_audit_log,
    require_doctor_or_admin_if_enforced,
    require_verified_doctor_if_enforced,
    verify_analysis_access_for_doctor,
)
from backend.utils.validators import validate_identifier

router = APIRouter(tags=["Frontend Compatibility (/api)"])

_CLASS_DISPLAY: Dict[str, str] = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
    "notumor": "No Tumor",
}

_STATUS_TO_FRONTEND: Dict[str, str] = {
    "pending": "Pending",
    "accepted": "Approved",
    "rejected": "Rejected",
    "corrected": "Corrected",
    "re_review_required": "Re-review Required",
}

_STATUS_TO_BACKEND: Dict[str, str] = {
    "pending": "pending",
    "approved": "accepted",
    "accepted": "accepted",
    "rejected": "rejected",
    "corrected": "corrected",
}


class FrontendProbabilityItem(BaseModel):
    label: str
    value: float


class FrontendScanResponse(BaseModel):
    id: str
    imageId: str
    analysisId: str
    patientId: str = "N/A"
    patientName: str = "Unidentified (research dataset)"
    date: str
    modality: str = "MRI"
    predictedClass: str
    confidence: float
    uncertainty: float
    uncertaintyMethod: str = "1 - prediction_score"
    tumorScore: float
    flagged: bool
    status: str
    reviewStatus: str
    probabilities: List[FrontendProbabilityItem]
    imageUrl: str
    heatmapUrl: Optional[str] = None
    heatmapDisclaimer: Optional[str] = None
    aiSummary: str
    originalSummary: Optional[str] = None
    factualCheckScore: Optional[float] = None
    radiologistNotes: str = ""
    disclaimer: str = PREDICTION_DISCLAIMER
    notice: str = PROTOTYPE_REVIEW_NOTICE
    mock: bool = False
    updatedAt: str


class FrontendReviewPayload(BaseModel):
    aiSummary: Optional[str] = Field(default=None, max_length=4000)
    radiologistNotes: Optional[str] = Field(default=None, max_length=2000)
    status: Optional[str] = Field(default=None)
    flagged: Optional[bool] = Field(default=None)


class FrontendMetricItem(BaseModel):
    name: str
    value: float


class FrontendPerClassItem(BaseModel):
    label: str
    precision: float
    recall: float
    f1: float


class FrontendSummaryQualityItem(BaseModel):
    metric: str
    score: float


class FrontendEvaluationResponse(BaseModel):
    available: bool
    modelMetrics: List[FrontendMetricItem] = Field(default_factory=list)
    perClass: List[FrontendPerClassItem] = Field(default_factory=list)
    summaryQuality: List[FrontendSummaryQualityItem] = Field(default_factory=list)
    confusionMatrixUrl: Optional[str] = None
    evaluatedImages: Optional[int] = None
    limitation: str = DATASET_LEAKAGE_LIMITATION
    message: Optional[str] = None


def _base_origin(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _serialize_frontend_scan(
    record: AnalysisResult,
    request: Request,
    settings: Settings,
    db: Optional[Session] = None,
) -> FrontendScanResponse:
    origin = _base_origin(request)
    latest_summary = record.summaries[0] if record.summaries else None
    latest_eval = (
        latest_summary.evaluations[0]
        if (latest_summary and latest_summary.evaluations)
        else None
    )
    latest_review = record.reviews[0] if record.reviews else None

    pred_key = str(record.predicted_class).lower()
    display_class = _CLASS_DISPLAY.get(pred_key, record.predicted_class)
    confidence = round(float(record.prediction_score), 4)
    uncertainty = round(max(0.0, min(1.0, 1.0 - confidence)), 4)

    class_scores = record.class_scores or {}
    probabilities = [
        FrontendProbabilityItem(
            label=_CLASS_DISPLAY.get(k.lower(), k),
            value=round(float(v) * 100.0, 1),
        )
        for k, v in class_scores.items()
    ]

    image_url = f"{origin}{settings.api_prefix}/images/{record.image_id}/file"
    heatmap_url = (
        f"{origin}{settings.api_prefix}/heatmaps/{record.analysis_id}"
        if record.heatmap_path
        else None
    )

    original_summary = latest_summary.generated_summary if latest_summary else None
    displayed_summary = (
        latest_review.corrected_summary
        if (latest_review and latest_review.corrected_summary)
        else (original_summary or "")
    )
    factual_score = (
        round(float(latest_eval.total_score) / 25.0, 4) if latest_eval else None
    )
    notes = (
        latest_review.reviewer_comments
        if (latest_review and latest_review.reviewer_comments)
        else ""
    )
    updated_dt = latest_review.reviewed_at if latest_review else record.created_at
    status_label = _STATUS_TO_FRONTEND.get(record.review_status, record.review_status)

    patient_code = "N/A"
    patient_name = "Unidentified (research dataset)"
    if record.patient_id is not None and db is not None:
        pat = db.get(Patient, record.patient_id)
        if pat:
            patient_code = pat.patient_id
            pat_user = db.get(User, pat.user_id)
            patient_name = pat_user.full_name if pat_user else pat.patient_id

    return FrontendScanResponse(
        id=record.analysis_id,
        imageId=record.image_id,
        analysisId=record.analysis_id,
        patientId=patient_code,
        patientName=patient_name,
        date=record.created_at.date().isoformat(),
        predictedClass=display_class,
        confidence=confidence,
        uncertainty=uncertainty,
        tumorScore=round(float(record.tumor_score), 4),
        flagged=bool(record.flagged),
        status=status_label,
        reviewStatus=record.review_status,
        probabilities=probabilities,
        imageUrl=image_url,
        heatmapUrl=heatmap_url,
        heatmapDisclaimer=HEATMAP_DISCLAIMER if heatmap_url else None,
        aiSummary=displayed_summary,
        originalSummary=original_summary,
        factualCheckScore=factual_score,
        radiologistNotes=notes,
        mock=bool(record.is_mock),
        updatedAt=updated_dt.isoformat(),
    )


def _find_analysis_by_scan_id(
    db: Session, scan_id: str, include_mock: bool
) -> AnalysisResult:
    """Resolve either an ``analysis_id`` or latest analysis for an ``image_id``."""
    safe_id = validate_identifier(scan_id, "scan_id")
    record = crud.get_analysis_result(db, safe_id)
    if record and (include_mock or not record.is_mock):
        return record

    matches, _ = crud.list_analysis_results(
        db,
        image_id=safe_id,
        include_mock=include_mock,
        offset=0,
        limit=1,
    )
    if matches:
        full = crud.get_analysis_result(db, matches[0].analysis_id)
        if full:
            return full

    raise ResourceNotFoundError(
        f"Scan analysis '{safe_id}' was not found."
    )


@router.get("/scans", response_model=List[FrontendScanResponse])
def list_scans_compat(
    request: Request,
    include_mock: Optional[bool] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> List[FrontendScanResponse]:
    """List analyzed MRI scans scoped to the doctor's active hospital.

    When called by an authenticated doctor with ``include_mock`` unset,
    historical ``RE_REVIEW_REQUIRED`` / mock records belonging to that hospital
    remain visible (explicitly labeled ``mock=true``) so doctors can inspect
    audit provenance and reprocess them.
    """
    allow_mock = (True if auth is not None else settings.mock_mode) if include_mock is None else include_mock
    offset = (page - 1) * page_size
    scoped_hid = auth.active_hospital_id if auth else None
    items, _ = crud.list_analysis_results(
        db,
        hospital_id=scoped_hid,
        include_mock=allow_mock,
        offset=offset,
        limit=page_size,
    )
    # Also include shared patient-queue reports (hospital_id IS NULL) so every verified
    # doctor can see them; once any one doctor accepts/approves, it is marked completed.
    if auth is not None and scoped_hid is not None:
        from sqlalchemy import select as _select
        shared_stmt = _select(AnalysisResult).where(
            AnalysisResult.hospital_id.is_(None)
        )
        if not allow_mock:
            shared_stmt = shared_stmt.where(AnalysisResult.is_mock.is_(False))
        shared_items = db.scalars(
            shared_stmt.order_by(AnalysisResult.created_at.desc()).limit(page_size)
        ).all()
        seen_ids = {it.analysis_id for it in items}
        for s_it in shared_items:
            if s_it.analysis_id not in seen_ids:
                items.append(s_it)
                seen_ids.add(s_it.analysis_id)
    results: List[FrontendScanResponse] = []
    for item in items:
        full = crud.get_analysis_result(db, item.analysis_id) or item
        results.append(_serialize_frontend_scan(full, request, settings, db=db))
    return results


@router.get("/scans/{scan_id}", response_model=FrontendScanResponse)
def get_scan_compat(
    scan_id: str,
    request: Request,
    include_mock: Optional[bool] = Query(default=None),
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> FrontendScanResponse:
    """Retrieve a single analyzed scan in the frontend-compatible shape."""
    allow_mock = (True if auth is not None else settings.mock_mode) if include_mock is None else include_mock
    record = _find_analysis_by_scan_id(db, scan_id, allow_mock)
    if auth:
        verify_analysis_access_for_doctor(db, auth, record)
    return _serialize_frontend_scan(record, request, settings, db=db)


@router.patch("/scans/{scan_id}/review", response_model=FrontendScanResponse)
def update_scan_review_compat(
    scan_id: str,
    payload: FrontendReviewPayload,
    request: Request,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    review_service: ReviewService = Depends(get_review_service),
) -> FrontendScanResponse:
    """Accept a frontend review PATCH and store it via ``ReviewService``.

    Always preserves the original AI-generated summary in ``human_reviews``.
    """
    record = _find_analysis_by_scan_id(db, scan_id, include_mock=settings.mock_mode)
    if auth:
        verify_analysis_access_for_doctor(db, auth, record)
    latest_summary = record.summaries[0] if record.summaries else None
    orig_text = latest_summary.generated_summary if latest_summary else None

    edited_text = payload.aiSummary.strip() if payload.aiSummary else None
    raw_status = (payload.status or "").strip().lower()
    mapped_status = _STATUS_TO_BACKEND.get(raw_status)

    # Preserve edited text as 'corrected' when changed or when saving a draft edit
    has_edit = bool(edited_text and edited_text != (orig_text or "").strip())
    if mapped_status in (None, "pending") and has_edit:
        mapped_status = "corrected"
    elif mapped_status is None:
        mapped_status = "corrected" if has_edit else "accepted"

    # Backend ReviewService requires accepted/rejected/corrected (never auto-approve)
    if mapped_status == "pending":
        if has_edit:
            mapped_status = "corrected"
        else:
            # Explicit re-check request: store comment & set analysis back to pending
            crud.create_human_review(
                db,
                review_id=f"REV_{uuid.uuid4().hex[:12].upper()}",
                analysis_id=record.analysis_id,
                original_summary=orig_text,
                corrected_summary=edited_text if has_edit else None,
                reviewer_comments=payload.radiologistNotes.strip() if payload.radiologistNotes else None,
                review_status="pending",
            )
            if payload.flagged is not None:
                record.flagged = bool(payload.flagged)
                crud._commit_or_rollback(db)
            db.expire_all()
            refreshed = crud.get_analysis_result(db, record.analysis_id) or record
            return _serialize_frontend_scan(refreshed, request, settings)

    if mapped_status == "corrected" and not edited_text:
        edited_text = orig_text or "Reviewer requested summary correction."

    review_service.submit_review(
        db,
        analysis_id=record.analysis_id,
        review_status=mapped_status,
        corrected_summary=edited_text if (has_edit or mapped_status == "corrected") else None,
        reviewer_comments=payload.radiologistNotes,
    )

    if payload.flagged is not None:
        current = crud.get_analysis_result(db, record.analysis_id)
        if current:
            current.flagged = bool(payload.flagged)
            crud._commit_or_rollback(db)

    db.expire_all()
    refreshed = crud.get_analysis_result(db, record.analysis_id) or record
    if auth:
        record_audit_log(
            db,
            action="compat_review_submitted",
            resource_type="analysis_result",
            resource_id=record.analysis_id,
            user_id=auth.user.id,
            hospital_id=auth.active_hospital_id,
            details={"review_status": refreshed.review_status},
        )
    return _serialize_frontend_scan(refreshed, request, settings, db=db)


@router.get("/evaluation", response_model=FrontendEvaluationResponse)
def get_evaluation_compat(
    request: Request,
    include_mock: bool = Query(default=False),
    _auth: Optional[AuthContext] = Depends(require_doctor_or_admin_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    evaluation_service: EvaluationService = Depends(get_evaluation_service),
) -> FrontendEvaluationResponse:
    """Return real evaluation metrics formatted for ``frontend/src/pages/Evaluation.jsx``.

    Never fabricates benchmark numbers. Returns empty lists and
    ``available=false`` until real held-out evaluation artifacts exist.
    """
    model_eval = evaluation_service.get_model_evaluation()
    summary_report = evaluation_service.get_summary_evaluation_report(
        db, include_mock=include_mock
    )

    model_metrics: List[FrontendMetricItem] = []
    per_class: List[FrontendPerClassItem] = []
    cls_data: Optional[Dict[str, Any]] = model_eval.get("classification_metrics")

    if cls_data:
        metric_map = [
            ("Accuracy", cls_data.get("accuracy")),
            ("Precision", cls_data.get("macro_precision")),
            ("Recall", cls_data.get("macro_recall")),
            ("F1-Score", cls_data.get("macro_f1")),
        ]
        for label, val in metric_map:
            if isinstance(val, (int, float)):
                model_metrics.append(
                    FrontendMetricItem(name=label, value=round(float(val) * 100.0, 2))
                )

        raw_per_class = cls_data.get("per_class") or {}
        for cls_key, stats in raw_per_class.items():
            if isinstance(stats, dict):
                per_class.append(
                    FrontendPerClassItem(
                        label=_CLASS_DISPLAY.get(str(cls_key).lower(), str(cls_key)),
                        precision=round(float(stats.get("precision", 0.0)) * 100.0, 2),
                        recall=round(float(stats.get("recall", 0.0)) * 100.0, 2),
                        f1=round(float(stats.get("f1_score", 0.0)) * 100.0, 2),
                    )
                )

    summary_quality: List[FrontendSummaryQualityItem] = []
    avg = summary_report.get("average_scores") or {}
    if avg.get("count", 0) > 0:
        quality_map = [
            ("Accuracy", avg.get("accuracy"), 5.0),
            ("Completeness", avg.get("completeness"), 5.0),
            ("No Invented Findings", avg.get("no_invented_findings"), 5.0),
            ("Clinical Clarity", avg.get("clarity"), 5.0),
            ("Cautious Wording", avg.get("cautious_wording"), 5.0),
            ("LLM Judge Score", avg.get("total_score"), 25.0),
        ]
        for label, val, denom in quality_map:
            if isinstance(val, (int, float)):
                summary_quality.append(
                    FrontendSummaryQualityItem(
                        metric=label,
                        score=round((float(val) / denom) * 100.0, 1),
                    )
                )

    cm_url = None
    if model_eval.get("confusion_matrix_url"):
        cm_url = f"{_base_origin(request)}{model_eval['confusion_matrix_url']}"

    available = bool(model_eval.get("available") or summary_report.get("available"))
    return FrontendEvaluationResponse(
        available=available,
        modelMetrics=model_metrics,
        perClass=per_class,
        summaryQuality=summary_quality,
        confusionMatrixUrl=cm_url,
        evaluatedImages=model_eval.get("evaluated_images"),
        message=model_eval.get("message") if not model_eval.get("available") else None,
    )
