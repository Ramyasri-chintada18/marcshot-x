"""Centralized configuration and relative path definitions for NeuroAssist AI.

All paths are resolved relative to the NeuroAssist-AI project root so scripts
run consistently regardless of the current working directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Project root: NeuroAssist-AI/
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dataset directories
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DIR: Path = DATASET_DIR / "raw"
PROCESSED_DIR: Path = DATASET_DIR / "processed"
SPLITS_DIR: Path = DATASET_DIR / "splits"

# Split CSV manifests
TRAIN_CSV: Path = SPLITS_DIR / "train.csv"
VAL_CSV: Path = SPLITS_DIR / "validation.csv"
TEST_CSV: Path = SPLITS_DIR / "test.csv"

# Reports directory and output files
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DATASET_REPORT_MD: Path = REPORTS_DIR / "dataset_report.md"
CLEANING_REPORT_CSV: Path = REPORTS_DIR / "cleaning_report.csv"
DATASET_MANIFEST_CSV: Path = REPORTS_DIR / "dataset_manifest.csv"
CLASS_DIST_PNG: Path = REPORTS_DIR / "class_distribution.png"
DATASET_STATS_JSON: Path = REPORTS_DIR / "dataset_statistics.json"
DIMENSION_DIST_PNG: Path = REPORTS_DIR / "dimension_distribution.png"
SAMPLE_IMAGES_PNG: Path = REPORTS_DIR / "sample_mri_images.png"
SAMPLE_BATCH_PNG: Path = REPORTS_DIR / "sample_batch_preview.png"
EDA_SUMMARY_JSON: Path = REPORTS_DIR / "eda_summary.json"
VALIDATION_SUMMARY_JSON: Path = REPORTS_DIR / "validation_summary.json"

# Configuration JSON files (single source of truth in configs/)
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
CLASS_MAPPING_PATH: Path = CONFIGS_DIR / "class_mapping.json"
PREPROCESSING_CONFIG_PATH: Path = CONFIGS_DIR / "preprocessing_config.json"

# Expected organizer archive name
DEFAULT_ZIP_NAME: str = "Mars-Shot-X-Dataset--main.zip"


def load_json_config(path: Path) -> dict[str, Any]:
    """Load a JSON configuration file with clear error reporting."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_class_mapping() -> dict[str, Any]:
    """Load class encoding and binary flagging mapping."""
    return load_json_config(CLASS_MAPPING_PATH)


def load_preprocessing_config() -> dict[str, Any]:
    """Load preprocessing, augmentation, cleaning, and splitting config."""
    return load_json_config(PREPROCESSING_CONFIG_PATH)


def to_project_relative(path: Path) -> str:
    """Return a POSIX-style relative path from PROJECT_ROOT when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def normalize_class_name(folder_name: str, mapping: dict[str, Any] | None = None) -> str | None:
    """Map a raw folder name to its canonical class name using class_mapping.json."""
    if mapping is None:
        mapping = load_class_mapping()
    key = folder_name.strip().lower()
    aliases: dict[str, str] = mapping["folder_aliases"]
    if key in aliases:
        return aliases[key]
    canonical_lower = {k.lower(): k for k in mapping["class_to_idx"].keys()}
    return canonical_lower.get(key)


def ensure_project_dirs() -> None:
    """Create standard output directories if they do not exist."""
    for directory in (RAW_DIR, PROCESSED_DIR, SPLITS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
