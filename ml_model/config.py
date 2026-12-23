"""Centralized configuration and single-source JSON loaders for `ml_model/`.

All paths resolve relative to the monorepo root so scripts work identically
on Windows, Linux, Kaggle, and Google Colab without hardcoded absolute paths.
No duplicate class mappings or preprocessing constants are stored here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Monorepo root: marcshot-x/ (or NeuroAssist-AI/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Single-source config directory
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
CLASS_MAPPING_PATH: Path = CONFIGS_DIR / "class_mapping.json"
PREPROCESSING_CONFIG_PATH: Path = CONFIGS_DIR / "preprocessing_config.json"
MODEL_CONFIG_PATH: Path = CONFIGS_DIR / "model_config.json"

# Dataset directories & split manifests (Member 1)
DATASET_DIR: Path = PROJECT_ROOT / "dataset"
RAW_DIR: Path = DATASET_DIR / "raw"
PROCESSED_DIR: Path = DATASET_DIR / "processed"
SPLITS_DIR: Path = DATASET_DIR / "splits"
TRAIN_CSV: Path = SPLITS_DIR / "train.csv"
VAL_CSV: Path = SPLITS_DIR / "validation.csv"
TEST_CSV: Path = SPLITS_DIR / "test.csv"

# Reports & Outputs
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
MEMBER1_VERIFICATION_MD: Path = REPORTS_DIR / "member1_verification.md"
MEMBER1_VERIFICATION_JSON: Path = REPORTS_DIR / "member1_verification.json"
TRAINING_REPORT_MD: Path = REPORTS_DIR / "training_report.md"
MODEL_COMPARISON_CSV: Path = REPORTS_DIR / "model_comparison.csv"
VALIDATION_METRICS_JSON: Path = REPORTS_DIR / "validation_metrics.json"
DATASET_MANIFEST_CSV: Path = REPORTS_DIR / "dataset_manifest.csv"
CLEANING_REPORT_CSV: Path = REPORTS_DIR / "cleaning_report.csv"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
HEATMAPS_DIR: Path = OUTPUTS_DIR / "heatmaps"
TRAINING_GRAPHS_DIR: Path = OUTPUTS_DIR / "training_graphs"

# ML Model paths
ML_MODEL_DIR: Path = PROJECT_ROOT / "ml_model"
WEIGHTS_DIR: Path = ML_MODEL_DIR / "weights"
BASELINE_CNN_WEIGHTS: Path = WEIGHTS_DIR / "baseline_cnn.pth"
BEST_MODEL_WEIGHTS: Path = WEIGHTS_DIR / "best_model.pth"
PRODUCTION_MODEL_WEIGHTS: Path = WEIGHTS_DIR / "brain_mri_model.pth"
TRAINING_HISTORY_JSON: Path = ML_MODEL_DIR / "training_history.json"
TENSORBOARD_DIR: Path = ML_MODEL_DIR / "runs"

# Agreed class mapping invariant (verified against configs/class_mapping.json)
EXPECTED_IDX_TO_API_KEY: dict[str, str] = {
    "0": "glioma",
    "1": "meningioma",
    "2": "notumor",
    "3": "pituitary",
}

EXPECTED_BINARY_BY_IDX: dict[int, int] = {
    0: 1,  # glioma -> potentially abnormal
    1: 1,  # meningioma -> potentially abnormal
    2: 0,  # notumor -> normal
    3: 1,  # pituitary -> potentially abnormal
}

DISCLAIMER: str = (
    "AI prediction requires qualified radiologist verification. "
    "Research prototype only; not a confirmed medical diagnosis."
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def save_json(data: dict[str, Any], path: Path) -> Path:
    """Write formatted UTF-8 JSON creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    return path


def load_class_mapping(path: Path = CLASS_MAPPING_PATH) -> dict[str, Any]:
    """Load and validate the authoritative class mapping JSON."""
    mapping = _load_json(path)
    # Support both Member 1 nested schema and legacy flat {"0": "glioma"} schema.
    if "class_to_idx" in mapping and "idx_to_class" in mapping:
        idx_to_class = {str(k): str(v) for k, v in mapping["idx_to_class"].items()}
        if "idx_to_api_key" in mapping:
            idx_to_api = {str(k): str(v) for k, v in mapping["idx_to_api_key"].items()}
        else:
            idx_to_api = {
                k: v.lower().replace(" ", "") for k, v in idx_to_class.items()
            }
            mapping["idx_to_api_key"] = idx_to_api
        validate_class_mapping_agreement(idx_to_api, mapping.get("binary_mapping"), idx_to_class)
        return mapping

    # Legacy flat schema fallback (read-only normalization)
    idx_to_api = {str(k): str(v).lower().replace(" ", "") for k, v in mapping.items()}
    validate_class_mapping_agreement(idx_to_api)
    return {
        "class_to_idx": {v: int(k) for k, v in idx_to_api.items()},
        "idx_to_class": idx_to_api,
        "idx_to_api_key": idx_to_api,
        "binary_mapping": {v: EXPECTED_BINARY_BY_IDX[int(k)] for k, v in idx_to_api.items()},
    }


def validate_class_mapping_agreement(
    idx_to_api_key: dict[str, str],
    binary_mapping: dict[str, int] | None = None,
    idx_to_class: dict[str, str] | None = None,
) -> None:
    """Fail fast if loaded class indices disagree with the team-agreed mapping."""
    if idx_to_api_key != EXPECTED_IDX_TO_API_KEY:
        raise ValueError(
            "Class mapping mismatch with team agreement! "
            f"Expected {EXPECTED_IDX_TO_API_KEY}, got {idx_to_api_key}. "
            "Coordinate with Member 1 before training."
        )
    if binary_mapping is not None and idx_to_class is not None:
        for idx_str, canonical_name in idx_to_class.items():
            expected_bin = EXPECTED_BINARY_BY_IDX[int(idx_str)]
            actual_bin = binary_mapping.get(canonical_name)
            if actual_bin != expected_bin:
                raise ValueError(
                    f"Binary mapping mismatch for class '{canonical_name}' (idx {idx_str}): "
                    f"expected {expected_bin}, got {actual_bin}."
                )


def load_preprocessing_config(path: Path = PREPROCESSING_CONFIG_PATH) -> dict[str, Any]:
    """Load Member 1's preprocessing config from `configs/preprocessing_config.json`."""
    cfg = _load_json(path)
    required_keys = {"image_size", "input_channels", "normalization"}
    missing = required_keys - set(cfg.keys())
    if missing:
        raise ValueError(f"preprocessing_config.json missing required keys: {sorted(missing)}")
    return cfg


def load_model_config(path: Path = MODEL_CONFIG_PATH) -> dict[str, Any]:
    """Load model/training metadata config from `configs/model_config.json`."""
    return _load_json(path)


def get_api_class_names(mapping: dict[str, Any] | None = None) -> list[str]:
    """Return lowercase API class names ordered by index 0..3."""
    if mapping is None:
        mapping = load_class_mapping()
    idx_to_api = mapping["idx_to_api_key"]
    return [idx_to_api[str(i)] for i in range(len(idx_to_api))]


def get_canonical_class_names(mapping: dict[str, Any] | None = None) -> list[str]:
    """Return canonical display class names ordered by index 0..3."""
    if mapping is None:
        mapping = load_class_mapping()
    idx_to_class = mapping["idx_to_class"]
    return [idx_to_class[str(i)] for i in range(len(idx_to_class))]


def get_tumor_api_keys(mapping: dict[str, Any] | None = None) -> list[str]:
    """Return API keys for classes whose binary flagging label is 1."""
    if mapping is None:
        mapping = load_class_mapping()
    idx_to_api = mapping["idx_to_api_key"]
    idx_to_class = mapping["idx_to_class"]
    binary_map = mapping["binary_mapping"]
    return [
        idx_to_api[str(i)]
        for i in range(len(idx_to_api))
        if int(binary_map[idx_to_class[str(i)]]) == 1
    ]


def get_normal_api_key(mapping: dict[str, Any] | None = None) -> str:
    """Return the API key for the normal (binary 0) class."""
    if mapping is None:
        mapping = load_class_mapping()
    idx_to_api = mapping["idx_to_api_key"]
    idx_to_class = mapping["idx_to_class"]
    binary_map = mapping["binary_mapping"]
    normals = [
        idx_to_api[str(i)]
        for i in range(len(idx_to_api))
        if int(binary_map[idx_to_class[str(i)]]) == 0
    ]
    if len(normals) != 1:
        raise ValueError(f"Expected exactly 1 normal class, found: {normals}")
    return normals[0]


def ensure_ml_dirs() -> None:
    """Create all output and weight directories needed by Member 2 scripts."""
    for directory in (
        WEIGHTS_DIR,
        REPORTS_DIR,
        PREDICTIONS_DIR,
        HEATMAPS_DIR,
        TRAINING_GRAPHS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
