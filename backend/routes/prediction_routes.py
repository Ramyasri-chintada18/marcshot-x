"""Prediction, full analysis pipeline, and Grad-CAM heatmap routes."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.config import Settings
from backend.database import crud
from backend.database.connection import get_db
from backend.routes import (
    calc_total_pages,
    get_app_settings,
    get_gradcam_service,
    get_image_service,
    get_model_service,
    get_summary_service,
    serialize_analysis,
    serialize_evaluation,
    serialize_review,
    serialize_summary,
)
from backend.schemas import (
    AnalysisDetailResponse,
    AnalyzeRequest,
    PaginatedAnalysesResponse,
    PredictionResponse,
    PredictRequest,
    StageFailure,
)
from backend.services.gradcam_service import GradCAMService
from backend.services.image_service import ImageService
from backend.services.model_service import ModelService
from backend.services.summary_service import SummaryService
from backend.utils.exceptions import AppException, ResourceNotFoundError
from backend.utils.permissions import (
    AuthContext,
    record_audit_log,
    require_verified_doctor_if_enforced,
    verify_analysis_access_for_doctor,
)
from backend.utils.response_handler import write_json_artifact
from backend.utils.validators import validate_identifier, validate_review_status

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Predictions & Analysis"])


def _resolve_image_for_inference(
    db: Session,
    image_id: str,
    settings: Settings,
    image_service: ImageService,
) -> tuple[str, Optional[Path]]:
    """Validate image_id and resolve file path.

    In real mode (``MOCK_MODE=false``), missing dataset images raise an error.
    In ``MOCK_MODE=true``, missing image files may still be demoed if the image
    ID is registered or valid, registering a placeholder metadata row only when
    needed for front-end smoke testing.
    """
    safe_id = validate_identifier(image_id, "image_id")
    if settings.mock_mode:
        try:
            path = image_service.get_safe_image_file_path(db, safe_id)
            return safe_id, path
        except AppException:
            # Ensure foreign key exists in mri_images for clearly labeled mock demo
            existing = crud.get_mri_image(db, safe_id)
            if not existing:
                crud.upsert_mri_image(
                    db,
                    image_id=safe_id,
                    image_path=f"mock/{safe_id}.png",
                    dataset_split="mock",
                )
            return safe_id, None

    path = image_service.get_safe_image_file_path(db, safe_id)
    return safe_id, path


@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_mri(
    payload: PredictRequest,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    image_service: ImageService = Depends(get_image_service),
    model_service: ModelService = Depends(get_model_service),
) -> PredictionResponse:
    """Run deep learning classification and abnormality flagging on one MRI image."""
    safe_id, image_path = _resolve_image_for_inference(
        db, payload.image_id, settings, image_service
    )
    output = model_service.predict_image(safe_id, image_path)

    analysis_id = f"ANL_{uuid.uuid4().hex[:12].upper()}"
    hospital_id = auth.active_hospital_id if auth else None
    doctor_id = auth.doctor.id if (auth and auth.doctor) else None
    record = crud.create_analysis_result(
        db,
        analysis_id=analysis_id,
        image_id=safe_id,
        hospital_id=hospital_id,
        patient_id=payload.patient_id,
        doctor_id=doctor_id,
        predicted_class=output.predicted_class,
        prediction_score=output.prediction_score,
        tumor_score=output.tumor_score,
        flagged=output.flagged,
        class_scores=output.class_scores,
        model_version=output.model_version,
        heatmap_path=None,
        inference_time=output.inference_time_ms,
        is_mock=output.is_mock,
        review_status="pending",
    )
    if auth:
        record_audit_log(
            db,
            action="mri_prediction_created",
            resource_type="analysis_result",
            resource_id=analysis_id,
            user_id=auth.user.id,
            hospital_id=hospital_id,
            details={"image_id": safe_id, "mock": output.is_mock},
        )
    response_payload = serialize_analysis(
        record, settings, flagging_threshold=output.flagging_threshold
    )
    write_json_artifact(
        settings.predictions_dir,
        record.analysis_id,
        response_payload.model_dump(mode="json"),
    )
    return response_payload


@router.post("/analyze", response_model=AnalysisDetailResponse, status_code=status.HTTP_201_CREATED)
def analyze_mri(
    payload: AnalyzeRequest,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    image_service: ImageService = Depends(get_image_service),
    model_service: ModelService = Depends(get_model_service),
    gradcam_service: GradCAMService = Depends(get_gradcam_service),
    summary_service: SummaryService = Depends(get_summary_service),
) -> AnalysisDetailResponse:
    """Run the complete analysis pipeline for one dataset MRI image.

    Preserves completed stages and reports any optional stage failure gracefully.
    """
    safe_id, image_path = _resolve_image_for_inference(
        db, payload.image_id, settings, image_service
    )
    output = model_service.predict_image(safe_id, image_path)
    analysis_id = f"ANL_{uuid.uuid4().hex[:12].upper()}"
    stage_failures: List[StageFailure] = []

    heatmap_path: Optional[str] = None
    if payload.include_heatmap:
        try:
            heatmap_path = gradcam_service.generate_heatmap(
                analysis_id=analysis_id,
                image_path=image_path,
                predicted_class=output.predicted_class,
                is_mock=output.is_mock,
            )
            if heatmap_path is None:
                stage_failures.append(
                    StageFailure(
                        stage="gradcam",
                        message="Grad-CAM heatmap could not be generated; model prediction was preserved.",
                    )
                )
        except Exception as exc:
            logger.warning("Grad-CAM stage error for %s: %s", analysis_id, exc)
            stage_failures.append(StageFailure(stage="gradcam", message=str(exc)))

    hospital_id = auth.active_hospital_id if auth else None
    doctor_id = auth.doctor.id if (auth and auth.doctor) else None
    record = crud.create_analysis_result(
        db,
        analysis_id=analysis_id,
        image_id=safe_id,
        hospital_id=hospital_id,
        patient_id=payload.patient_id,
        doctor_id=doctor_id,
        predicted_class=output.predicted_class,
        prediction_score=output.prediction_score,
        tumor_score=output.tumor_score,
        flagged=output.flagged,
        class_scores=output.class_scores,
        model_version=output.model_version,
        heatmap_path=heatmap_path,
        inference_time=output.inference_time_ms,
        is_mock=output.is_mock,
        review_status="pending",
    )
    if auth:
        record_audit_log(
            db,
            action="mri_analysis_created",
            resource_type="analysis_result",
            resource_id=analysis_id,
            user_id=auth.user.id,
            hospital_id=hospital_id,
            details={"image_id": safe_id, "patient_id": payload.patient_id, "mock": output.is_mock},
        )

    summary_resp = None
    eval_resp = None

    if payload.include_summary:
        try:
            summary_record = summary_service.generate_summary(db, analysis_id)
            summary_resp = serialize_summary(summary_record)
            if payload.include_evaluation:
                try:
                    eval_record = summary_service.evaluate_summary(
                        db, summary_record.summary_id
                    )
                    eval_resp = serialize_evaluation(eval_record)
                except AppException as exc:
                    stage_failures.append(
                        StageFailure(stage="summary_evaluation", message=exc.message)
                    )
                except Exception as exc:
                    stage_failures.append(
                        StageFailure(stage="summary_evaluation", message=str(exc))
                    )
        except AppException as exc:
            stage_failures.append(
                StageFailure(stage="summary_generation", message=exc.message)
            )
        except Exception as exc:
            stage_failures.append(
                StageFailure(stage="summary_generation", message=str(exc))
            )

    analysis_resp = serialize_analysis(
        record, settings, flagging_threshold=output.flagging_threshold
    )
    write_json_artifact(
        settings.predictions_dir,
        record.analysis_id,
        analysis_resp.model_dump(mode="json"),
    )

    return AnalysisDetailResponse(
        analysis=analysis_resp,
        summary=summary_resp,
        evaluation=eval_resp,
        reviews=[],
        stage_failures=stage_failures,
        mock=bool(record.is_mock),
    )


@router.get("/analyses", response_model=PaginatedAnalysesResponse)
def list_analyses(
    image_id: Optional[str] = Query(default=None),
    flagged: Optional[bool] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    include_mock: bool = Query(
        default=True,
        description="Set false to exclude MOCK_MODE development records.",
    ),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> PaginatedAnalysesResponse:
    """List persisted analysis results scoped to the authenticated doctor's active hospital."""
    safe_image = validate_identifier(image_id, "image_id") if image_id else None
    norm_status = validate_review_status(review_status) if review_status else None
    offset = (page - 1) * page_size
    scoped_hospital_id = auth.active_hospital_id if auth else None

    items, total = crud.list_analysis_results(
        db,
        image_id=safe_image,
        hospital_id=scoped_hospital_id,
        flagged=flagged,
        review_status=norm_status,
        include_mock=include_mock,
        offset=offset,
        limit=page_size,
    )
    return PaginatedAnalysesResponse(
        items=[serialize_analysis(rec, settings) for rec in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=calc_total_pages(total, page_size),
    )


@router.get("/analyses/{analysis_id}", response_model=AnalysisDetailResponse)
def get_analysis_detail(
    analysis_id: str,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> AnalysisDetailResponse:
    """Retrieve a complete analysis record including summaries, evaluations, and reviews."""
    safe_id = validate_identifier(analysis_id, "analysis_id")
    record = crud.get_analysis_result(db, safe_id)
    if not record:
        raise ResourceNotFoundError(f"Analysis '{safe_id}' was not found.")
    if auth:
        verify_analysis_access_for_doctor(db, auth, record)
        record_audit_log(
            db,
            action="analysis_viewed",
            resource_type="analysis_result",
            resource_id=safe_id,
            user_id=auth.user.id,
            hospital_id=auth.active_hospital_id,
        )

    latest_summary = record.summaries[0] if record.summaries else None
    latest_eval = (
        latest_summary.evaluations[0]
        if (latest_summary and latest_summary.evaluations)
        else None
    )
    return AnalysisDetailResponse(
        analysis=serialize_analysis(record, settings),
        summary=serialize_summary(latest_summary) if latest_summary else None,
        evaluation=serialize_evaluation(latest_eval) if latest_eval else None,
        reviews=[serialize_review(r) for r in record.reviews],
        stage_failures=[],
        mock=bool(record.is_mock),
    )


@router.get("/heatmaps/{analysis_id}")
def get_heatmap(
    analysis_id: str,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    gradcam_service: GradCAMService = Depends(get_gradcam_service),
) -> FileResponse:
    """Serve the Grad-CAM model attention heatmap PNG for an analysis."""
    safe_id = validate_identifier(analysis_id, "analysis_id")
    record = crud.get_analysis_result(db, safe_id)
    if not record:
        raise ResourceNotFoundError(f"Analysis '{safe_id}' was not found.")
    if auth:
        verify_analysis_access_for_doctor(db, auth, record)

    heatmap_file = gradcam_service.get_heatmap_file_path(
        safe_id, record.heatmap_path
    )
    return FileResponse(path=str(heatmap_file), media_type="image/png")
