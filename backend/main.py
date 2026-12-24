"""FastAPI application entrypoint for NeuroAssist AI – Brain MRI Review Assistant."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import APIRouter, FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import __version__
from backend.config import Settings, get_settings
from backend.database.connection import SessionLocal, init_db
from backend.routes import (
    admin_routes,
    auth_routes,
    dashboard_routes,
    doctor_routes,
    evaluation_routes,
    examination_routes,
    frontend_compat_routes,
    hospital_routes,
    image_routes,
    patient_routes,
    prediction_routes,
    review_routes,
    summary_routes,
)
from backend.services.hospital_service import seed_demo_hospitals
from backend.services.examination_service import flag_mock_approved_reports
from backend.services.user_service import ensure_initial_super_admin
from backend.schemas import HealthResponse, ModuleStatus
from backend.services.evaluation_service import EvaluationService
from backend.services.gradcam_service import GradCAMService
from backend.services.image_service import ImageService
from backend.services.model_service import ModelService
from backend.services.review_service import ReviewService
from backend.services.summary_service import SummaryService
from backend.utils.exceptions import AppException
from backend.utils.response_handler import configure_logging, error_response

logger = logging.getLogger(__name__)


def _check_database_health() -> ModuleStatus:
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
        return ModuleStatus(available=True, detail="SQLite connection healthy.")
    except Exception as exc:
        logger.error("Database health check failed: %s", exc)
        return ModuleStatus(available=False, detail=f"Database error: {exc}")


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Factory creating the configured FastAPI application instance."""
    settings = custom_settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s API v%s (env=%s, mock_mode=%s)",
            settings.app_name,
            __version__,
            settings.app_env,
            settings.mock_mode,
        )
        settings.ensure_output_dirs()
        init_db()

        # Idempotently seed fictional demo hospitals, initial Super Admin, and flag mock-approved reports
        try:
            with SessionLocal() as db:
                if settings.seed_demo_hospitals:
                    seed_demo_hospitals(db)
                ensure_initial_super_admin(db, settings)
                remediation = flag_mock_approved_reports(db)
                if remediation["count_flagged"]:
                    logger.warning(
                        "Flagged %d mock-approved report(s) as RE_REVIEW_REQUIRED: %s",
                        remediation["count_flagged"],
                        remediation["flagged_analysis_ids"],
                    )
        except Exception as exc:
            logger.warning("Auth startup seeding skipped: %s", exc)

        # Sync organizer dataset manifest if populated (never crashes if empty)
        try:
            with SessionLocal() as db:
                count, sources = application.state.image_service.sync_manifest_to_db(db)
                logger.info(
                    "Dataset manifest sync finished: %d images (sources=%s)",
                    count,
                    sources,
                )
        except Exception as exc:
            logger.warning("Dataset manifest sync skipped at startup: %s", exc)

        # Load trained model once during startup when weights & architecture exist
        try:
            application.state.model_service.load_model()
        except Exception as exc:
            logger.warning("Model startup loading failed gracefully: %s", exc)

        # Re-initialize Grad-CAM status after model load attempt
        application.state.gradcam_service = GradCAMService(
            settings=settings,
            model_service=application.state.model_service,
        )

        yield
        logger.info("Shutting down %s API.", settings.app_name)

    application = FastAPI(
        title="NeuroAssist AI API",
        version=__version__,
        description=(
            "Research prototype backend for **NeuroAssist AI – Brain MRI Review Assistant**. "
            "Provides dataset browsing, deep learning prediction integration, Grad-CAM "
            "attention visualization, preliminary AI summary generation, LLM-as-Judge "
            "evaluation, held-out model evaluation metrics, and radiologist review workflows. "
            "Not a clinically validated medical device; all outputs require radiologist verification."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.api_prefix}/openapi.json",
        lifespan=lifespan,
    )

    # Wire shared settings and services into app.state
    application.state.settings = settings
    application.state.image_service = ImageService(settings=settings)
    application.state.model_service = ModelService(settings=settings)
    application.state.gradcam_service = GradCAMService(
        settings=settings,
        model_service=application.state.model_service,
    )
    application.state.summary_service = SummaryService(settings=settings)
    application.state.evaluation_service = EvaluationService(settings=settings)
    application.state.review_service = ReviewService()

    # Restricted CORS configuration for the React + Vite frontend
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type",
            "Authorization",
            "Accept",
            "X-Request-ID",
            "X-CSRF-Token",
            "X-Hospital-Id",
        ],
    )

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "method=%s path=%s status=%d request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            request_id,
        )
        return response

    # -----------------------------------------------------------------------
    # Centralized error handling
    # -----------------------------------------------------------------------

    @application.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException):
        return error_response(
            status_code=exc.status_code,
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
            request_id=getattr(request.state, "request_id", None),
        )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ):
        return error_response(
            status_code=422,
            error_code="validation_error",
            message="Request validation failed.",
            details={"errors": jsonable_encoder(exc.errors())},
            request_id=getattr(request.state, "request_id", None),
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ):
        return error_response(
            status_code=exc.status_code,
            error_code="http_error",
            message=str(exc.detail),
            request_id=getattr(request.state, "request_id", None),
        )

    @application.exception_handler(SQLAlchemyError)
    async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
        logger.exception("Database error on %s", request.url.path)
        return error_response(
            status_code=500,
            error_code="database_error",
            message="A database error occurred while processing the request.",
            request_id=getattr(request.state, "request_id", None),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s: %s", request.url.path, exc)
        return error_response(
            status_code=500,
            error_code="internal_error",
            message="An unexpected server error occurred.",
            request_id=getattr(request.state, "request_id", None),
        )

    # -----------------------------------------------------------------------
    # Versioned API router (/api/v1)
    # -----------------------------------------------------------------------
    api_router = APIRouter(prefix=settings.api_prefix)

    @api_router.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check(request: Request) -> HealthResponse:
        db_status = _check_database_health()
        model_svc = request.app.state.model_service
        model_cfg = settings.get_model_config()
        model_status = ModuleStatus(**model_svc.get_status())
        gradcam_status = ModuleStatus(**request.app.state.gradcam_service.get_status())
        summary_status = ModuleStatus(
            **request.app.state.summary_service.get_summary_status()
        )
        judge_status = ModuleStatus(
            **request.app.state.summary_service.get_judge_status()
        )
        checkpoint_available = model_svc._has_valid_weights_file()
        selected_model = (
            model_cfg.get("selected_architecture")
            or model_cfg.get("architecture")
            or None
        )
        dataset_available = any(
            p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif"}
            for p in settings.dataset_dir.rglob("*")
            if p.is_file()
        ) if settings.dataset_dir.is_dir() else False
        overall_status = "healthy" if db_status.available else "degraded"
        return HealthResponse(
            status=overall_status,
            app_name=settings.app_name,
            version=__version__,
            environment=settings.app_env,
            mock_mode=settings.mock_mode,
            dataset_available=dataset_available,
            model_loaded=bool(model_svc.model_loaded),
            selected_model=str(selected_model) if selected_model else None,
            model_version=model_svc.model_version,
            checkpoint_available=bool(checkpoint_available),
            inference_available=bool(model_svc.model_loaded),
            gradcam_available=bool(gradcam_status.available),
            database=db_status,
            model=model_status,
            gradcam=gradcam_status,
            summary_generator=summary_status,
            llm_judge=judge_status,
        )

    api_router.include_router(auth_routes.router)
    api_router.include_router(hospital_routes.router)
    api_router.include_router(doctor_routes.router)
    api_router.include_router(patient_routes.router)
    api_router.include_router(admin_routes.router)
    api_router.include_router(examination_routes.router)
    api_router.include_router(image_routes.router)
    api_router.include_router(prediction_routes.router)
    api_router.include_router(summary_routes.router)
    api_router.include_router(evaluation_routes.router)
    api_router.include_router(review_routes.router)
    api_router.include_router(dashboard_routes.router)

    application.include_router(api_router)
    # Mount backward-compatible /api routes for existing frontend/src/services/api.js
    application.include_router(frontend_compat_routes.router, prefix="/api")

    @application.get("/", tags=["Health"])
    def root_info():
        return {
            "app_name": settings.app_name,
            "version": __version__,
            "api_prefix": settings.api_prefix,
            "health": f"{settings.api_prefix}/health",
            "docs": "/docs",
            "mock_mode": settings.mock_mode,
        }

    return application


app = create_app()
