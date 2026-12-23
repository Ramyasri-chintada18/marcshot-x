"""Gemini and Groq API configuration for NeuroAssist AI (Member 3)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from generative_ai.config import ENV_PATH
from generative_ai.utils.logger import get_logger
from generative_ai.utils.retry_handler import execute_with_retry

logger = get_logger(__name__)


class LLMConfigurationError(RuntimeError):
    """Raised when LLM API credentials or model configuration are invalid."""


class LLMAPIError(RuntimeError):
    """Raised when a live LLM API request fails after bounded retries."""


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class LLMSettings:
    """Validated runtime settings loaded from environment variables."""

    api_key: str
    generator_model: str
    judge_model: str
    mock_mode: bool
    temperature: float
    timeout_sec: float
    max_retries: int
    provider: str = "gemini"

    def masked_summary(self) -> dict[str, Any]:
        """Return safe non-secret config info suitable for logging."""
        return {
            "provider": self.provider,
            "api_key_configured": bool(self.api_key),
            "generator_model": self.generator_model or "(unset)",
            "judge_model": self.judge_model or "(unset)",
            "mock_mode": self.mock_mode,
            "temperature": self.temperature,
            "timeout_sec": self.timeout_sec,
            "max_retries": self.max_retries,
        }


def load_llm_settings(env_path: Path = ENV_PATH, override: bool = False) -> LLMSettings:
    """Load LLM settings from project root `.env` (supports Groq & Gemini)."""
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=override)

    explicit_provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    generic_key = (os.getenv("LLM_API_KEY") or "").strip()

    if explicit_provider in {"groq", "gemini"}:
        provider = explicit_provider
    elif gemini_key and gemini_key.lower() not in {"your_api_key_here", "replace_me"}:
        provider = "gemini"
    elif generic_key.startswith("gsk_"):
        provider = "groq"
    else:
        provider = "gemini"

    if provider == "groq":
        api_key = generic_key or (os.getenv("GROQ_API_KEY") or "").strip()
        generator_model = (os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL") or "").strip()
        judge_model = (os.getenv("LLM_JUDGE_MODEL") or generator_model).strip()
    else:
        api_key = gemini_key
        generator_model = (os.getenv("GEMINI_MODEL") or "").strip()
        judge_model = (os.getenv("GEMINI_JUDGE_MODEL") or generator_model).strip()

    mock_mode = _parse_bool(os.getenv("MOCK_MODE"), default=True)
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    timeout_sec = float(os.getenv("LLM_TIMEOUT", "60"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))

    return LLMSettings(
        api_key=api_key,
        generator_model=generator_model,
        judge_model=judge_model,
        mock_mode=mock_mode,
        temperature=temperature,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        provider=provider,
    )


def validate_live_settings(settings: LLMSettings, role: str = "generator") -> str:
    """Ensure API key and model ID are configured when running in live mode."""
    key_var = "LLM_API_KEY" if settings.provider == "groq" else "GEMINI_API_KEY"
    if not settings.api_key or settings.api_key.lower() in {"your_api_key_here", "replace_me"}:
        raise LLMConfigurationError(f"{key_var} is missing or still a placeholder.")
    model_id = settings.generator_model if role == "generator" else settings.judge_model
    if not model_id or model_id.lower() in {"your_model_name_here", "replace_me"}:
        env_var = ("LLM_MODEL" if role == "generator" else "LLM_JUDGE_MODEL") if settings.provider == "groq" else ("GEMINI_MODEL" if role == "generator" else "GEMINI_JUDGE_MODEL")
        raise LLMConfigurationError(f"{env_var} is missing or still a placeholder.")
    return model_id


def create_groq_client(settings: LLMSettings | None = None, role: str = "generator") -> Any:
    if settings is None:
        settings = load_llm_settings()
    validate_live_settings(settings, role=role)
    from groq import Groq
    return Groq(api_key=settings.api_key, timeout=settings.timeout_sec)


def create_gemini_client(settings: LLMSettings | None = None, role: str = "generator") -> Any:
    if settings is None:
        settings = load_llm_settings()
    validate_live_settings(settings, role=role)
    from google import genai
    from google.genai import types
    return genai.Client(api_key=settings.api_key, http_options=types.HttpOptions(timeout=int(settings.timeout_sec * 1000)))


def call_gemini_json(
    *,
    system_instruction: str,
    user_content: str,
    role: str = "generator",
    settings: LLMSettings | None = None,
    client: Any | None = None,
    temperature: float | None = None,
) -> tuple[str, str]:
    """Call configured LLM provider (`gemini` or `groq`) returning `(raw_json_text, model_id)`."""
    if settings is None:
        settings = load_llm_settings()
    model_id = validate_live_settings(settings, role=role)
    temp = settings.temperature if temperature is None else float(temperature)

    if settings.provider == "groq":
        if client is None:
            client = create_groq_client(settings=settings, role=role)

        def _invoke_groq() -> str:
            response = client.chat.completions.create(
                model=model_id,
                temperature=temp,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_content},
                ],
            )
            content = response.choices[0].message.content
            if not content:
                raise LLMAPIError(f"Groq model '{model_id}' returned an empty response.")
            return str(content)

        try:
            return execute_with_retry(_invoke_groq, max_retries=settings.max_retries), model_id
        except LLMAPIError:
            raise
        except Exception as exc:
            logger.error("Groq %s call failed (model=%s): %s", role, model_id, type(exc).__name__)
            raise LLMAPIError(f"Groq {role} API request failed for model '{model_id}': {exc}") from exc

    if client is None:
        client = create_gemini_client(settings=settings, role=role)
    from google.genai import types
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temp,
        response_mime_type="application/json",
    )

    def _invoke() -> str:
        response = client.models.generate_content(model=model_id, contents=user_content, config=config)
        text = getattr(response, "text", None)
        if not text:
            raise LLMAPIError(f"Gemini model '{model_id}' returned an empty response.")
        return str(text)

    try:
        return execute_with_retry(_invoke, max_retries=settings.max_retries), model_id
    except LLMAPIError:
        raise
    except Exception as exc:
        logger.error("Gemini %s call failed (model=%s): %s", role, model_id, type(exc).__name__)
        raise LLMAPIError(f"Gemini {role} API request failed for model '{model_id}': {exc}") from exc
