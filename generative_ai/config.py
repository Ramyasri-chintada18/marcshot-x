"""Centralized paths, thresholds, and single-source class config loaders for Member 3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Monorepo root: marcshot-x/
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Package & config paths
GENAI_DIR: Path = PROJECT_ROOT / "generative_ai"
RUBRIC_PATH: Path = GENAI_DIR / "rubric.json"
MOCK_PREDICTIONS_PATH: Path = GENAI_DIR / "examples" / "mock_predictions.json"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
CLASS_MAPPING_PATH: Path = CONFIGS_DIR / "class_mapping.json"
PREPROCESSING_CONFIG_PATH: Path = CONFIGS_DIR / "preprocessing_config.json"
MODEL_CONFIG_PATH: Path = CONFIGS_DIR / "model_config.json"
ENV_PATH: Path = PROJECT_ROOT / ".env"

# Evaluation & outputs
EVALUATION_DIR: Path = PROJECT_ROOT / "evaluation"
MANUAL_REVIEW_CSV: Path = EVALUATION_DIR / "manual_review.csv"
EVAL_RESULTS_DIR: Path = EVALUATION_DIR / "results"
SUMMARY_SCORES_JSON: Path = EVAL_RESULTS_DIR / "summary_scores.json"
SUMMARY_RESULTS_CSV: Path = EVAL_RESULTS_DIR / "summary_results.csv"
JUDGE_COMPARISON_CSV: Path = EVAL_RESULTS_DIR / "judge_comparison.csv"
EVAL_METRICS_JSON: Path = EVAL_RESULTS_DIR / "evaluation_metrics.json"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
MEMBER3_VERIFICATION_MD: Path = REPORTS_DIR / "member3_dependency_verification.md"
MEMBER3_VERIFICATION_JSON: Path = REPORTS_DIR / "member3_dependency_verification.json"
SUMMARY_EVAL_MD: Path = REPORTS_DIR / "summary_evaluation.md"
HALLUCINATION_REPORT_MD: Path = REPORTS_DIR / "hallucination_report.md"
RUBRIC_IMPROVEMENT_MD: Path = REPORTS_DIR / "rubric_improvement_report.md"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
SUMMARIES_DIR: Path = OUTPUTS_DIR / "summaries"
SUMMARIES_CACHE_PATH: Path = SUMMARIES_DIR / "cache.json"
DOCUMENTATION_DIR: Path = PROJECT_ROOT / "documentation"

# Configurable engineering thresholds
LOW_CONFIDENCE_THRESHOLD: float = 0.70
CLASS_SCORE_SUM_TOLERANCE: float = 0.02
TUMOR_SCORE_TOLERANCE: float = 0.02
MAX_REGENERATION_ATTEMPTS: int = 2

# Initial summary quality gate thresholds (out of 25; refine via manual evaluation)
QUALITY_PASS_MIN_SCORE: int = 22
QUALITY_REVISE_MIN_SCORE: int = 18

SUPPORTED_CLASSES: tuple[str, ...] = ("glioma", "meningioma", "notumor", "pituitary")
TUMOR_CLASSES: tuple[str, ...] = ("glioma", "meningioma", "pituitary")
NORMAL_CLASS: str = "notumor"

HUMAN_REVIEW_DISCLAIMER: str = (
    "This result is preliminary and requires qualified radiologist verification."
)


def load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file returning a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def save_json(data: dict[str, Any] | list[Any], path: Path) -> Path:
    """Write formatted UTF-8 JSON creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    return path


def load_rubric(path: Path = RUBRIC_PATH) -> dict[str, Any]:
    """Load the versioned LLM-as-Judge evaluation rubric."""
    return load_json(path)


def ensure_genai_dirs() -> None:
    """Create Member 3 output and evaluation result directories."""
    for directory in (EVAL_RESULTS_DIR, REPORTS_DIR, SUMMARIES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
