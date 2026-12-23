"""Input and filesystem path validation utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Set

from backend.utils.exceptions import InvalidInputError

SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ALLOWED_SPLITS: Set[str] = {"train", "validation", "val", "test"}
ALLOWED_REVIEW_STATUSES: Set[str] = {"pending", "accepted", "rejected", "corrected"}


def validate_identifier(value: str, field_name: str = "id") -> str:
    """Ensure an identifier contains only safe characters and no path separators."""
    cleaned = (value or "").strip()
    if not cleaned:
        raise InvalidInputError(f"{field_name} must not be empty.")
    if ".." in cleaned or "/" in cleaned or "\\" in cleaned:
        raise InvalidInputError(
            f"Invalid {field_name}: path traversal characters are not allowed."
        )
    if not SAFE_ID_PATTERN.match(cleaned):
        raise InvalidInputError(
            f"Invalid {field_name}: only letters, numbers, underscores, and hyphens are allowed."
        )
    return cleaned


def validate_dataset_split(split: str) -> str:
    """Validate and normalize dataset split filter names."""
    cleaned = (split or "").strip().lower()
    if cleaned not in ALLOWED_SPLITS:
        raise InvalidInputError(
            f"Invalid dataset split '{split}'. Allowed values: train, validation, test."
        )
    return "validation" if cleaned == "val" else cleaned


def validate_review_status(status: str) -> str:
    """Validate a radiologist review status value."""
    cleaned = (status or "").strip().lower()
    if cleaned not in ALLOWED_REVIEW_STATUSES:
        raise InvalidInputError(
            f"Invalid review_status '{status}'. Allowed values: "
            "pending, accepted, rejected, corrected."
        )
    return cleaned


def resolve_safe_path(base_dir: Path, target_path: Path | str) -> Path:
    """Resolve ``target_path`` and verify it stays strictly inside ``base_dir``.

    Prevents directory traversal attacks via ``..`` or absolute overrides.
    """
    base_resolved = base_dir.resolve()
    candidate = Path(target_path)
    if not candidate.is_absolute():
        candidate = base_resolved / candidate
    resolved = candidate.resolve()

    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise InvalidInputError(
            "Access denied: resolved file path escapes the permitted directory."
        ) from exc

    return resolved


def validate_image_extension(path: Path) -> None:
    """Verify a file path uses an allowed image file extension."""
    if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise InvalidInputError(
            f"Unsupported image extension '{path.suffix}'."
        )
