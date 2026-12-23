"""Bounded retry handler with exponential backoff for transient LLM API errors."""

from __future__ import annotations

from typing import Callable, TypeVar

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

T = TypeVar("T")


def _is_retryable_error(exc: BaseException) -> bool:
    """Identify transient rate-limit, timeout, and network/5xx API failures."""
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadTimeout, TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "rate limit", "resource_exhausted", "temporarily unavailable", "503", "504", "timeout"))


def execute_with_retry(
    func: Callable[[], T],
    max_retries: int = 3,
    min_wait_sec: float = 1.0,
    max_wait_sec: float = 10.0,
) -> T:
    """Execute ``func`` with bounded exponential backoff on transient failures."""
    attempts = max(1, int(max_retries))

    @retry(
        reraise=True,
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=1, min=min_wait_sec, max=max_wait_sec),
        retry=retry_if_exception(_is_retryable_error),
    )
    def _wrapped() -> T:
        return func()

    return _wrapped()
