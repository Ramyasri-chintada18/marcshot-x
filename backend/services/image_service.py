"""Dataset manifest and MRI image management service.

Reads organizer-provided dataset manifests created by Member 1 without
modifying splits or creating new datasets. Ground-truth labels are strictly
excluded from image listing and prediction responses.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT, Settings, get_settings
from backend.database import crud
from backend.database.models import MRIImage
from backend.utils.exceptions import (
    DatasetNotReadyError,
    InvalidInputError,
    ResourceNotFoundError,
)
from backend.utils.validators import (
    ALLOWED_IMAGE_EXTENSIONS,
    resolve_safe_path,
    validate_dataset_split,
    validate_identifier,
    validate_image_extension,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ManifestEntry:
    """Single image entry parsed from Member 1's dataset manifests."""

    image_id: str
    image_path: Path
    relative_path: str
    dataset_split: str
    # Internal only: never expose in prediction/image-listing APIs!
    _ground_truth_label: Optional[str] = None


class ImageService:
    """Manages safe access to organizer-provided brain MRI dataset images."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @staticmethod
    def _derive_image_id(row: Dict[str, str], filepath: str, split: str, index: int) -> str:
        """Use explicit image_id column if provided, otherwise build a collision-free ID.

        Uses a deterministic hash of the normalized file path rather than the
        parent class folder name so distinct images never collide and
        ground-truth labels are not leaked through auto-derived IDs.
        """
        explicit = (
            row.get("image_id")
            or row.get("id")
            or row.get("scan_id")
            or ""
        ).strip()
        if explicit:
            cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", explicit).strip("_")
            if cleaned:
                return cleaned[:128]

        normalized_key = filepath.replace("\\", "/").strip().lower()
        digest = hashlib.sha1(f"{split}:{normalized_key}:{index}".encode("utf-8")).hexdigest()[:10].upper()
        return f"{split}_MRI_{digest}"

    def _resolve_manifest_image_path(self, raw_path: str) -> Optional[Path]:
        """Resolve a manifest image path safely inside dataset/ or project root."""
        if not raw_path:
            return None
        candidate = Path(raw_path.strip())
        dataset_dir = self.settings.dataset_dir.resolve()

        # Check relative to project root first, then relative to dataset dir
        attempts: List[Path] = []
        if candidate.is_absolute():
            attempts.append(candidate)
        else:
            attempts.append(PROJECT_ROOT / candidate)
            attempts.append(dataset_dir / candidate)

        for attempt in attempts:
            try:
                resolved = resolve_safe_path(dataset_dir, attempt)
                return resolved
            except InvalidInputError:
                continue
        return None

    def _parse_csv_manifest(
        self, csv_path: Path, default_split: Optional[str] = None
    ) -> List[ManifestEntry]:
        """Parse a single CSV manifest prepared by Member 1."""
        entries: List[ManifestEntry] = []
        if not csv_path.is_file():
            return entries

        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    return entries

                normalized_fields = {f.strip().lower(): f for f in reader.fieldnames}
                path_col = (
                    normalized_fields.get("filepath")
                    or normalized_fields.get("image_path")
                    or normalized_fields.get("processed_path")
                    or normalized_fields.get("raw_path")
                    or normalized_fields.get("path")
                    or normalized_fields.get("file_path")
                )
                if not path_col:
                    return entries

                split_col = (
                    normalized_fields.get("split")
                    or normalized_fields.get("dataset_split")
                )
                label_col = (
                    normalized_fields.get("label")
                    or normalized_fields.get("canonical_class")
                    or normalized_fields.get("class")
                    or normalized_fields.get("category")
                )

                for idx, row in enumerate(reader, start=1):
                    raw_file = (row.get(path_col) or "").strip()
                    if not raw_file:
                        continue

                    raw_split = (
                        row.get(split_col) if split_col else None
                    ) or default_split or "unspecified"
                    split = raw_split.strip().lower()
                    if split == "val":
                        split = "validation"

                    resolved = self._resolve_manifest_image_path(raw_file)
                    if resolved is None:
                        logger.warning(
                            "Skipping manifest entry outside dataset directory: %s",
                            raw_file,
                        )
                        continue

                    if resolved.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                        continue

                    normalized_row = {
                        k.strip().lower(): (v or "") for k, v in row.items()
                    }
                    image_id = self._derive_image_id(normalized_row, raw_file, split, idx)
                    try:
                        rel_path = resolved.relative_to(PROJECT_ROOT).as_posix()
                    except ValueError:
                        rel_path = resolved.relative_to(
                            self.settings.dataset_dir
                        ).as_posix()

                    gt_label = (row.get(label_col) or "").strip().lower() if label_col else None
                    entries.append(
                        ManifestEntry(
                            image_id=image_id,
                            image_path=resolved,
                            relative_path=rel_path,
                            dataset_split=split,
                            _ground_truth_label=gt_label or None,
                        )
                    )
        except OSError as exc:
            logger.error("Failed reading manifest %s: %s", csv_path, exc)

        return entries

    def load_manifest_entries(self) -> Tuple[List[ManifestEntry], List[str]]:
        """Load dataset image metadata from Member 1's manifests.

        Priority:
        1. ``dataset/splits/{train,validation,test}.csv``
        2. ``reports/dataset_manifest.csv``
        """
        sources: List[str] = []
        entries_by_id: Dict[str, ManifestEntry] = {}

        splits_dir = self.settings.dataset_dir / "splits"
        for split_name in ("train", "validation", "test"):
            split_csv = splits_dir / f"{split_name}.csv"
            parsed = self._parse_csv_manifest(split_csv, default_split=split_name)
            if parsed:
                sources.append(f"dataset/splits/{split_name}.csv")
                for entry in parsed:
                    entries_by_id[entry.image_id] = entry

        if not entries_by_id:
            manifest_csv = self.settings.dataset_manifest_file
            parsed = self._parse_csv_manifest(manifest_csv)
            if parsed:
                sources.append("reports/dataset_manifest.csv")
                for entry in parsed:
                    entries_by_id[entry.image_id] = entry

        return list(entries_by_id.values()), sources

    def sync_manifest_to_db(self, db: Session) -> Tuple[int, List[str]]:
        """Synchronize manifest image entries into the SQLite ``mri_images`` table."""
        entries, sources = self.load_manifest_entries()
        for entry in entries:
            crud.upsert_mri_image(
                db,
                image_id=entry.image_id,
                image_path=entry.relative_path,
                dataset_split=entry.dataset_split,
            )
        return len(entries), sources

    def list_images(
        self,
        db: Session,
        *,
        dataset_split: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Tuple[List[MRIImage], int, bool]:
        """Return paginated MRI images without ground-truth labels."""
        normalized_split = (
            validate_dataset_split(dataset_split) if dataset_split else None
        )
        page_size = min(max(page_size, 1), self.settings.max_page_size)
        offset = (max(page, 1) - 1) * page_size

        # Sync if DB table has no images yet but manifests exist
        existing_items, existing_total = crud.list_mri_images(
            db, dataset_split=None, offset=0, limit=1
        )
        if existing_total == 0:
            self.sync_manifest_to_db(db)

        items, total = crud.list_mri_images(
            db,
            dataset_split=normalized_split,
            offset=offset,
            limit=page_size,
        )
        _, all_total = crud.list_mri_images(db, dataset_split=None, offset=0, limit=1)
        return items, total, all_total > 0

    def get_image_record(self, db: Session, image_id: str) -> MRIImage:
        """Retrieve and validate an image metadata record by ID."""
        safe_id = validate_identifier(image_id, "image_id")
        record = crud.get_mri_image(db, safe_id)
        if not record:
            # Try one manifest sync in case new manifest rows were populated
            self.sync_manifest_to_db(db)
            record = crud.get_mri_image(db, safe_id)
        if not record:
            raise ResourceNotFoundError(
                f"MRI image '{safe_id}' was not found in the registered dataset."
            )
        return record

    def get_safe_image_file_path(self, db: Session, image_id: str) -> Path:
        """Resolve an MRI image file path strictly inside ``dataset/``."""
        record = self.get_image_record(db, image_id)
        dataset_dir = self.settings.dataset_dir.resolve()

        candidate = Path(record.image_path)
        if not candidate.is_absolute():
            # image_path may be stored relative to project root or dataset dir
            root_candidate = PROJECT_ROOT / candidate
            if root_candidate.exists():
                candidate = root_candidate
            else:
                candidate = dataset_dir / candidate

        resolved = resolve_safe_path(dataset_dir, candidate)
        validate_image_extension(resolved)

        if not resolved.is_file():
            raise DatasetNotReadyError(
                f"Image file for '{record.image_id}' is missing from the dataset directory.",
                details={"image_id": record.image_id},
            )
        return resolved

    def get_dataset_statistics(self, db: Session) -> Dict[str, object]:
        """Return dataset image counts by split without exposing individual labels."""
        entries, sources = self.load_manifest_entries()
        if entries:
            splits: Dict[str, int] = {}
            for entry in entries:
                splits[entry.dataset_split] = splits.get(entry.dataset_split, 0) + 1
            return {
                "total_images": len(entries),
                "splits": splits,
                "manifest_sources": sources,
                "dataset_ready": True,
                "note": None,
            }

        db_splits = crud.count_mri_images_by_split(db)
        total = sum(db_splits.values())
        return {
            "total_images": total,
            "splits": db_splits,
            "manifest_sources": ["database"] if total > 0 else [],
            "dataset_ready": total > 0,
            "note": (
                None
                if total > 0
                else "No dataset images found. Populate Mars-Shot-X-Dataset--main.zip "
                "using Member 1's data_pipeline manifests."
            ),
        }

    def get_evaluation_test_entries(self) -> List[ManifestEntry]:
        """Return held-out test split entries *with* ground-truth labels for evaluation only."""
        test_csv = self.settings.dataset_dir / "splits" / "test.csv"
        if not test_csv.is_file():
            raise DatasetNotReadyError(
                "Held-out test manifest 'dataset/splits/test.csv' was not found."
            )
        entries = self._parse_csv_manifest(test_csv, default_split="test")
        labeled = [e for e in entries if e._ground_truth_label]
        if not labeled:
            raise DatasetNotReadyError(
                "Held-out test manifest contains no labeled images for evaluation."
            )
        return labeled
