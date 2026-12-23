"""Structured logging configuration and uniform JSON error response helpers."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi.responses import JSONResponse

from backend.utils.validators import resolve_safe_path, validate_identifier


class StructuredLogFormatter(logging.Formatter):
    """Lightweight JSON log formatter avoiding sensitive payloads."""

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure root logging with structured JSON output."""
    root_logger = logging.getLogger()
    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger.setLevel(level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredLogFormatter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(StructuredLogFormatter())


def error_response(
    *,
    status_code: int,
    error_code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
    request_id: Optional[str] = None,
) -> JSONResponse:
    """Build a consistent JSON error payload for API clients."""
    content: Dict[str, Any] = {
        "error": {
            "code": error_code,
            "message": message,
            "details": details or {},
        }
    }
    if request_id:
        content["error"]["request_id"] = request_id
    return JSONResponse(status_code=status_code, content=content)


def write_json_artifact(
    base_dir: Path,
    artifact_id: str,
    payload: Dict[str, Any],
) -> Optional[Path]:
    """Safely write a JSON output artifact inside ``base_dir``.

    Failures are logged and do not break the parent API response.
    """
    logger = logging.getLogger(__name__)
    try:
        safe_id = validate_identifier(artifact_id, "artifact_id")
        base_dir.mkdir(parents=True, exist_ok=True)
        out_path = resolve_safe_path(base_dir, f"{safe_id}.json")
        out_path.write_text(
            json.dumps(payload, indent=2, default=str, ensure_ascii=False),
            encoding="utf-8",
        )
        return out_path
    except Exception as exc:
        logger.warning(
            "Failed to persist JSON artifact '%s' in %s: %s",
            artifact_id,
            base_dir,
            exc,
        )
        return None
