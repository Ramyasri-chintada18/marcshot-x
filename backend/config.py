"""Application configuration loaded from environment variables and .env files.

All relative filesystem paths are resolved consistently against the project
root (the parent directory of ``backend/``).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
BACKEND_DIR: Path = Path(__file__).resolve().parent

DEFAULT_CLASS_MAPPING: Dict[str, str] = {
    "0": "glioma",
    "1": "meningioma",
    "2": "notumor",
    "3": "pituitary",
}

DEFAULT_PREPROCESSING_CONFIG: Dict[str, Any] = {
    "image_size": [224, 224],
    "channels": 3,
    "normalize_mean": [0.485, 0.456, 0.406],
    "normalize_std": [0.229, 0.224, 0.225],
}

PREDICTION_DISCLAIMER = (
    "AI prediction requires radiologist verification. "
    "Research prototype only; not a definitive medical diagnosis."
)

HEATMAP_DISCLAIMER = (
    "Grad-CAM heatmap is a model attention visualization, "
    "not a confirmed tumor boundary or anatomical segmentation."
)

SUMMARY_DISCLAIMER = (
    "Preliminary AI-generated summary for research review only. "
    "Mandatory radiologist verification required before any clinical consideration."
)

JUDGE_DISCLAIMER = (
    "LLM-as-Judge scores are automated quality checks only and do not "
    "constitute proof of clinical correctness. Human review is required."
)

PROTOTYPE_REVIEW_NOTICE = (
    "Prototype notice: reviewer actions are demonstration functionality "
    "without production authentication or authorization."
)

DATASET_LEAKAGE_LIMITATION = (
    "The organizer-provided dataset contains individual brain MRI images "
    "without patient-level identifiers. Images cannot be verified as belonging "
    "to distinct patients, creating potential data-leakage risk across splits."
)


class Settings(BaseSettings):
    """Strongly typed configuration settings for NeuroAssist AI API."""

    model_config = SettingsConfigDict(
        env_file=(
            str(BACKEND_DIR / ".env"),
            str(PROJECT_ROOT / ".env"),
        ),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="NeuroAssist AI")
    app_env: str = Field(default="development")
    api_prefix: str = Field(default="/api/v1")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)

    frontend_url: str = Field(default="http://localhost:5173")
    additional_cors_origins: str = Field(default="")

    database_url: str = Field(default="sqlite:///./neuroassist.db")

    dataset_path: str = Field(default="dataset")
    dataset_manifest_path: str = Field(default="reports/dataset_manifest.csv")
    model_path: str = Field(default="ml_model/weights/brain_mri_model.pth")
    model_config_path: str = Field(default="configs/model_config.json")
    class_mapping_path: str = Field(default="configs/class_mapping.json")
    preprocessing_config_path: str = Field(
        default="configs/preprocessing_config.json"
    )

    heatmaps_output_dir: str = Field(default="outputs/heatmaps")
    predictions_output_dir: str = Field(default="outputs/predictions")
    summaries_output_dir: str = Field(default="outputs/summaries")
    evaluation_results_dir: str = Field(default="evaluation/results")

    flagging_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    model_version: str = Field(default="unconfigured")

    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="")
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="openai/gpt-oss-120b")
    llm_provider: str = Field(default="groq")
    llm_api_key: str = Field(default="")
    llm_model: str = Field(default="openai/gpt-oss-120b")
    llm_generator_model: str = Field(default="openai/gpt-oss-120b")
    llm_judge_model: str = Field(default="openai/gpt-oss-20b")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_retries: int = Field(default=3, ge=0, le=10)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0, le=120.0)

    # Authentication & Multi-Hospital settings
    jwt_secret_key: str = Field(default="")
    jwt_algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=15, ge=1, le=1440)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=90)
    password_reset_expire_minutes: int = Field(default=30, ge=5, le=240)
    refresh_cookie_name: str = Field(default="neuroassist_refresh_token")
    csrf_cookie_name: str = Field(default="neuroassist_csrf_token")
    cookie_secure: bool = Field(default=False)
    cookie_samesite: str = Field(default="lax")
    admin_email: str = Field(default="")
    admin_password: str = Field(default="")
    admin_full_name: str = Field(default="Platform Super Admin")
    seed_demo_hospitals: bool = Field(default=True)
    enforce_auth_on_mri_routes: bool = Field(default=True)

    mock_mode: bool = Field(default=True)
    log_level: str = Field(default="INFO")
    max_page_size: int = Field(default=100, ge=1, le=500)

    @field_validator("api_prefix")
    @classmethod
    def _normalize_api_prefix(cls, value: str) -> str:
        prefix = value.strip() or "/api/v1"
        if not prefix.startswith("/"):
            prefix = f"/{prefix}"
        return prefix.rstrip("/")

    def resolve_path(self, raw_path: str) -> Path:
        """Resolve a config path relative to the project root."""
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate.resolve()
        return (PROJECT_ROOT / candidate).resolve()

    @property
    def dataset_dir(self) -> Path:
        return self.resolve_path(self.dataset_path)

    @property
    def dataset_manifest_file(self) -> Path:
        return self.resolve_path(self.dataset_manifest_path)

    @property
    def model_file(self) -> Path:
        return self.resolve_path(self.model_path)

    @property
    def model_config_file(self) -> Path:
        return self.resolve_path(self.model_config_path)

    @property
    def class_mapping_file(self) -> Path:
        return self.resolve_path(self.class_mapping_path)

    @property
    def preprocessing_config_file(self) -> Path:
        return self.resolve_path(self.preprocessing_config_path)

    @property
    def heatmaps_dir(self) -> Path:
        return self.resolve_path(self.heatmaps_output_dir)

    @property
    def predictions_dir(self) -> Path:
        return self.resolve_path(self.predictions_output_dir)

    @property
    def summaries_dir(self) -> Path:
        return self.resolve_path(self.summaries_output_dir)

    @property
    def evaluation_dir(self) -> Path:
        return self.resolve_path(self.evaluation_results_dir)

    @property
    def resolved_database_url(self) -> str:
        """Resolve relative SQLite paths consistently to the project root."""
        url = self.database_url.strip()
        if url.startswith("sqlite:///") and url != "sqlite:///:memory:":
            raw_db_path = url.replace("sqlite:///", "", 1)
            db_path = Path(raw_db_path)
            if not db_path.is_absolute():
                db_path = (PROJECT_ROOT / db_path).resolve()
            return f"sqlite:///{db_path.as_posix()}"
        return url

    @property
    def cors_origins(self) -> List[str]:
        origins: List[str] = []
        primary = self.frontend_url.strip().rstrip("/")
        if primary:
            origins.append(primary)
            if "localhost" in primary:
                alt = primary.replace("localhost", "127.0.0.1")
                if alt not in origins:
                    origins.append(alt)
            elif "127.0.0.1" in primary:
                alt = primary.replace("127.0.0.1", "localhost")
                if alt not in origins:
                    origins.append(alt)
        if self.additional_cors_origins:
            for item in self.additional_cors_origins.split(","):
                cleaned = item.strip().rstrip("/")
                if cleaned and cleaned not in origins:
                    origins.append(cleaned)
        return origins

    def load_json_config(
        self, path: Path, default: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Load a JSON config file safely, returning default when empty/missing."""
        if not path.is_file():
            return dict(default)
        try:
            content = path.read_text(encoding="utf-8").strip()
            if not content:
                return dict(default)
            data = json.loads(content)
            if isinstance(data, dict) and data:
                return data
            return dict(default)
        except (OSError, json.JSONDecodeError):
            return dict(default)

    def get_class_mapping(self) -> Dict[str, str]:
        """Return index-string -> class-label mapping from shared config.

        Supports both the legacy flat mapping (``{"0": "glioma", ...}``) and
        the nested schema containing ``idx_to_api_key`` / ``idx_to_class``.
        """
        loaded = self.load_json_config(
            self.class_mapping_file, DEFAULT_CLASS_MAPPING
        )
        if "idx_to_api_key" in loaded and isinstance(loaded["idx_to_api_key"], dict):
            nested = loaded["idx_to_api_key"]
            return {str(k): str(v) for k, v in nested.items()}
        if "idx_to_class" in loaded and isinstance(loaded["idx_to_class"], dict):
            nested = loaded["idx_to_class"]
            return {
                str(k): str(v).lower().replace(" ", "")
                for k, v in nested.items()
            }
        # Only keep numeric index keys if present; fall back to defaults otherwise
        numeric = {str(k): str(v) for k, v in loaded.items() if str(k).isdigit()}
        return numeric if numeric else dict(DEFAULT_CLASS_MAPPING)

    def get_preprocessing_config(self) -> Dict[str, Any]:
        """Return preprocessing parameters from shared config."""
        merged = dict(DEFAULT_PREPROCESSING_CONFIG)
        loaded = self.load_json_config(self.preprocessing_config_file, {})
        merged.update(loaded)
        return merged

    def get_model_config(self) -> Dict[str, Any]:
        """Return model configuration metadata from shared config."""
        return self.load_json_config(self.model_config_file, {})

    def get_effective_flagging_threshold(self) -> float:
        """Prefer validation-selected threshold from model_config.json when present."""
        model_cfg = self.get_model_config()
        flag_cfg = model_cfg.get("flagging")
        if isinstance(flag_cfg, dict):
            sel = flag_cfg.get("selected_threshold")
            if isinstance(sel, (int, float)) and 0.0 <= float(sel) <= 1.0:
                return float(sel)
        for key in ("flagging_threshold", "abnormality_threshold", "threshold"):
            val = model_cfg.get(key)
            if isinstance(val, (int, float)) and 0.0 <= float(val) <= 1.0:
                return float(val)
        return self.flagging_threshold

    def get_effective_model_version(self) -> str:
        """Return model version from model_config.json or env override."""
        model_cfg = self.get_model_config()
        version = model_cfg.get("model_version") or model_cfg.get("version")
        if version:
            return str(version)
        return self.model_version

    def ensure_output_dirs(self) -> None:
        """Ensure backend output directories exist."""
        for directory in (
            self.heatmaps_dir,
            self.predictions_dir,
            self.summaries_dir,
            self.evaluation_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance (clear cache in tests if env changes)."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the cached Settings instance (useful for pytest fixtures)."""
    get_settings.cache_clear()


# Ensure env vars loaded via os.environ are respected for external SDKs
def has_gemini_credentials(settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    api_key = cfg.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
    return bool(api_key.strip())


def has_groq_credentials(settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    candidates = (
        cfg.groq_api_key,
        cfg.llm_api_key,
        os.getenv("GROQ_API_KEY", ""),
        os.getenv("LLM_API_KEY", ""),
    )
    for raw in candidates:
        val = (raw or "").strip()
        if val and val.lower() not in {
            "your_api_key_here",
            "your_groq_api_key_here",
            "existing_groq_api_key",
            "replace_me",
        }:
            return True
    return False


def get_effective_groq_api_key(settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    for raw in (
        cfg.groq_api_key,
        cfg.llm_api_key,
        os.getenv("GROQ_API_KEY", ""),
        os.getenv("LLM_API_KEY", ""),
    ):
        val = (raw or "").strip()
        if val and val.lower() not in {
            "your_api_key_here",
            "your_groq_api_key_here",
            "existing_groq_api_key",
            "replace_me",
        }:
            return val
    return ""


def get_effective_generator_model(settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    return (
        os.getenv("LLM_GENERATOR_MODEL")
        or cfg.llm_generator_model
        or os.getenv("LLM_MODEL")
        or cfg.llm_model
        or os.getenv("GROQ_MODEL")
        or cfg.groq_model
        or "openai/gpt-oss-120b"
    ).strip()


def get_effective_judge_model(settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    return (
        os.getenv("LLM_JUDGE_MODEL")
        or cfg.llm_judge_model
        or "openai/gpt-oss-20b"
    ).strip()
