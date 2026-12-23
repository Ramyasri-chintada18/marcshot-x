"""Dataset image listing, metadata, file serving, and statistics routes."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT, Settings
from backend.database.connection import get_db
from backend.database.models import AnalysisResult, MRIImage
from backend.routes import calc_total_pages, get_app_settings, get_image_service
from backend.schemas import (
    DatasetStatisticsResponse,
    ImageMetadataResponse,
    PaginatedImagesResponse,
)
from backend.services.image_service import ImageService
from backend.utils.exceptions import ResourceNotFoundError
from backend.utils.permissions import (
    AuthContext,
    require_verified_doctor_if_enforced,
    verify_analysis_access_for_doctor,
)
from backend.utils.validators import validate_dataset_split

router = APIRouter(
    tags=["Images & Dataset"],
    dependencies=[Depends(require_verified_doctor_if_enforced)],
)


def _to_image_response(record, settings: Settings) -> ImageMetadataResponse:
    return ImageMetadataResponse(
        image_id=record.image_id,
        filename=Path(record.image_path).name,
        dataset_split=record.dataset_split,
        file_url=f"{settings.api_prefix}/images/{record.image_id}/file",
        created_at=record.created_at,
    )


@router.get("/images", response_model=PaginatedImagesResponse)
def list_images(
    dataset_split: Optional[str] = Query(
        default=None,
        description="Filter by dataset split: train, validation, or test",
    ),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    image_service: ImageService = Depends(get_image_service),
) -> PaginatedImagesResponse:
    """List available dataset MRI images (ground-truth labels excluded)."""
    items, total, dataset_ready = image_service.list_images(
        db,
        dataset_split=dataset_split,
        page=page,
        page_size=page_size,
    )
    notice = (
        None
        if dataset_ready
        else "Dataset manifests are currently empty. Extract Mars-Shot-X-Dataset--main.zip using Member 1's pipeline."
    )
    normalized_split = (
        validate_dataset_split(dataset_split) if dataset_split else None
    )
    return PaginatedImagesResponse(
        items=[_to_image_response(rec, settings) for rec in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=calc_total_pages(total, page_size),
        dataset_split=normalized_split,
        dataset_ready=dataset_ready,
        notice=notice,
    )


@router.get("/images/{image_id}", response_model=ImageMetadataResponse)
def get_image_details(
    image_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    image_service: ImageService = Depends(get_image_service),
) -> ImageMetadataResponse:
    """Retrieve safe metadata for a single MRI image ID (no ground-truth label)."""
    record = image_service.get_image_record(db, image_id)
    return _to_image_response(record, settings)


from backend.utils.validators import validate_dataset_split

@router.get("/images/{image_id}/file")
def get_image_file(
    image_id: str,
    auth: Optional[AuthContext] = Depends(require_verified_doctor_if_enforced),
    db: Session = Depends(get_db),
    image_service: ImageService = Depends(get_image_service),
) -> FileResponse:
    """Serve an organizer dataset image OR an authorized patient-uploaded MRI scan."""
    # Check if this image belongs to a patient upload first
    mri_row = db.get(MRIImage, image_id)
    if mri_row and mri_row.dataset_split == "patient_upload":
        if auth:
            analysis = db.scalar(
                select(AnalysisResult).where(AnalysisResult.image_id == image_id)
            )
            if analysis:
                verify_analysis_access_for_doctor(db, auth, analysis)
        uploads_root = (PROJECT_ROOT / "outputs" / "patient_uploads").resolve()
        file_path = (PROJECT_ROOT / mri_row.image_path).resolve()
        if uploads_root not in file_path.parents or not file_path.is_file():
            raise ResourceNotFoundError(f"Uploaded image '{image_id}' was not found.")
        media_type, _ = mimetypes.guess_type(str(file_path))
        return FileResponse(path=str(file_path), media_type=media_type or "image/png")

    file_path = image_service.get_safe_image_file_path(db, image_id)
    media_type, _ = mimetypes.guess_type(str(file_path))
    return FileResponse(path=str(file_path), media_type=media_type or "application/octet-stream")


@router.get("/dataset/statistics", response_model=DatasetStatisticsResponse)
def get_dataset_statistics(
    db: Session = Depends(get_db),
    image_service: ImageService = Depends(get_image_service),
) -> DatasetStatisticsResponse:
    """Return aggregate dataset counts by split."""
    stats = image_service.get_dataset_statistics(db)
    return DatasetStatisticsResponse(**stats)
