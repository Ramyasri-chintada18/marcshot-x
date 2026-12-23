"""Secret-safe structured logger that redacts API keys and tokens."""

from __future__ import annotations

import logging
import re

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"gsk_[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(api[_-]?key\s*[:=]\s*)['\"]?[^\s'\"]+['\"]?", re.IGNORECASE),
    re.compile(r"(bearer\s+)[A-Za-z0-9\-_\.]{16,}", re.IGNORECASE),
]


class _SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for pattern in _SECRET_PATTERNS:
            msg = pattern.sub(
                lambda m: (m.group(1) + "[REDACTED]") if m.lastindex else "[REDACTED_SECRET]",
                msg,
            )
        record.msg = msg
        record.args = ()
        return True


def get_logger(name: str = "neuroassist.generative_ai", level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger with secret redaction enabled."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        handler.addFilter(_SecretRedactingFilter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
