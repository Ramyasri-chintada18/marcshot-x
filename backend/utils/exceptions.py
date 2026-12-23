"""Domain-specific exception types mapped to consistent HTTP responses."""

from __future__ import annotations

from typing import Any, Dict, Optional


class AppException(Exception):
    """Base application exception carrying an HTTP status code and error code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "internal_error",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class InvalidInputError(AppException):
    """Raised when request parameters or identifiers fail validation."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=400,
            error_code="invalid_input",
            details=details,
        )


class ResourceNotFoundError(AppException):
    """Raised when a requested resource does not exist."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=404,
            error_code="not_found",
            details=details,
        )


class ModelUnavailableError(AppException):
    """Raised when model weights or architecture are unavailable in real mode."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="model_unavailable",
            details=details,
        )


class DatasetNotReadyError(AppException):
    """Raised when dataset manifests or image files have not been prepared."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="dataset_not_ready",
            details=details,
        )


class EvaluationUnavailableError(AppException):
    """Raised when evaluation artifacts have not yet been generated."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=404,
            error_code="evaluation_unavailable",
            details=details,
        )


class ExternalServiceError(AppException):
    """Raised when an external LLM or downstream AI service fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_code: str = "external_service_error",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )
