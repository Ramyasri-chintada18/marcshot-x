"""Cryptographic security, password hashing, JWT, cookies, and input validation helpers."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from email_validator import EmailNotValidError, validate_email as _validate_email_lib
from fastapi import Request, Response
from pwdlib import PasswordHash

from backend.config import Settings
from backend.utils.exceptions import AuthenticationError, AuthorizationError, InvalidInputError

logger = logging.getLogger(__name__)

# Recommended Argon2id hasher via pwdlib
_password_hasher = PasswordHash.recommended()

# Process-local fallback secret only when JWT_SECRET_KEY is not configured in dev/testing
_ephemeral_secret: Optional[str] = None

_PASSWORD_UPPER_RE = re.compile(r"[A-Z]")
_PASSWORD_LOWER_RE = re.compile(r"[a-z]")
_PASSWORD_DIGIT_RE = re.compile(r"[0-9]")
_PASSWORD_SPECIAL_RE = re.compile(r"[^A-Za-z0-9\s]")
_PHONE_RE = re.compile(r"^[0-9+\-\s()]{7,20}$")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    """SQLite can return naive datetimes even with timezone=True; normalize to UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_jwt_secret(settings: Settings) -> str:
    """Return configured JWT secret key, or a warning-logged ephemeral secret in dev."""
    global _ephemeral_secret
    configured = (settings.jwt_secret_key or "").strip()
    if configured and configured != "replace_with_secure_random_secret":
        return configured
    if settings.app_env.lower() == "production":
        raise RuntimeError(
            "JWT_SECRET_KEY must be set to a strong random secret in production."
        )
    if _ephemeral_secret is None:
        _ephemeral_secret = secrets.token_urlsafe(48)
        logger.warning(
            "JWT_SECRET_KEY is not configured; using an ephemeral dev secret "
            "(tokens invalidate on restart). Set JWT_SECRET_KEY in backend/.env."
        )
    return _ephemeral_secret


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    if not password or not password_hash:
        return False
    try:
        return _password_hasher.verify(password, password_hash)
    except Exception:
        return False


def validate_password_strength(password: str) -> str:
    """Enforce strong password requirements."""
    if not password or len(password) < 8:
        raise InvalidInputError("Password must be at least 8 characters long.")
    if len(password) > 128:
        raise InvalidInputError("Password must be at most 128 characters long.")
    if not _PASSWORD_UPPER_RE.search(password):
        raise InvalidInputError("Password must include at least one uppercase letter.")
    if not _PASSWORD_LOWER_RE.search(password):
        raise InvalidInputError("Password must include at least one lowercase letter.")
    if not _PASSWORD_DIGIT_RE.search(password):
        raise InvalidInputError("Password must include at least one number.")
    if not _PASSWORD_SPECIAL_RE.search(password):
        raise InvalidInputError("Password must include at least one special character.")
    return password


def normalize_and_validate_email(email: str) -> str:
    """Validate email format and return normalized lowercase address."""
    cleaned = (email or "").strip().lower()
    if not cleaned:
        raise InvalidInputError("Email address is required.")
    try:
        info = _validate_email_lib(
            cleaned,
            check_deliverability=False,
            test_environment=True,
        )
        return info.normalized.lower()
    except EmailNotValidError as exc:
        raise InvalidInputError(f"Invalid email address: {exc}") from exc


def validate_phone(phone: str) -> str:
    cleaned = (phone or "").strip()
    if not _PHONE_RE.match(cleaned):
        raise InvalidInputError("Enter a valid mobile/contact number (7-20 digits/symbols).")
    return cleaned


def generate_opaque_token(nbytes: int = 48) -> str:
    """Generate a cryptographically random URL-safe token."""
    return secrets.token_urlsafe(nbytes)


def hash_token(token: str) -> str:
    """Compute SHA-256 hex digest of a refresh or password-reset token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(
    *,
    settings: Settings,
    user_id: int,
    role: str,
    session_id: int,
    hospital_id: Optional[int] = None,
) -> tuple[str, int]:
    """Create a short-lived signed JWT access token.

    Returns ``(token_str, expires_in_seconds)``.
    """
    now = utcnow()
    expires_delta = timedelta(minutes=settings.access_token_expire_minutes)
    exp = now + expires_delta
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "role": role,
        "sid": session_id,
        "hospital_id": hospital_id,
        "type": "access",
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(
        payload,
        get_jwt_secret(settings),
        algorithm=settings.jwt_algorithm,
    )
    return token, int(expires_delta.total_seconds())


def decode_access_token(token: str, settings: Settings) -> Dict[str, Any]:
    """Validate signature, expiration, and claims of an access JWT."""
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(settings),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "role", "sid", "exp", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError(
            "Access token has expired.", error_code="token_expired"
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError(
            "Invalid access token.", error_code="invalid_token"
        ) from exc

    if payload.get("type") != "access":
        raise AuthenticationError("Invalid token type.", error_code="invalid_token")
    return payload


def set_auth_cookies(
    response: Response,
    *,
    settings: Settings,
    refresh_token: str,
    csrf_token: str,
    max_age_seconds: int,
) -> None:
    """Attach HttpOnly refresh token cookie and readable CSRF cookie."""
    samesite = settings.cookie_samesite.lower()
    if samesite not in ("lax", "strict", "none"):
        samesite = "lax"

    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=refresh_token,
        max_age=max_age_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite=samesite,  # type: ignore[arg-type]
        path="/",
    )
    response.set_cookie(
        key=settings.csrf_cookie_name,
        value=csrf_token,
        max_age=max_age_seconds,
        httponly=False,
        secure=settings.cookie_secure,
        samesite=samesite,  # type: ignore[arg-type]
        path="/",
    )


def clear_auth_cookies(response: Response, *, settings: Settings) -> None:
    """Remove refresh and CSRF cookies on logout."""
    response.delete_cookie(key=settings.refresh_cookie_name, path="/")
    response.delete_cookie(key=settings.csrf_cookie_name, path="/")


def verify_csrf_double_submit(request: Request, settings: Settings) -> None:
    """Verify X-CSRF-Token header matches CSRF cookie when using cookie-based auth."""
    cookie_csrf = request.cookies.get(settings.csrf_cookie_name, "")
    header_csrf = request.headers.get("X-CSRF-Token", "")
    if not cookie_csrf:
        return
    if not header_csrf or not hmac.compare_digest(cookie_csrf, header_csrf):
        raise AuthorizationError(
            "CSRF token verification failed.", error_code="csrf_invalid"
        )
