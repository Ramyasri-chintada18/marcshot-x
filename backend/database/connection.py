"""SQLAlchemy database connection and session lifecycle management."""

from __future__ import annotations

import logging
from typing import Generator

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    """Enforce foreign key constraints on every SQLite connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def build_engine(database_url: str | None = None) -> Engine:
    """Create a configured SQLAlchemy engine for SQLite or other dialects."""
    url = database_url or get_settings().resolved_database_url
    connect_args: dict = {}
    engine_kwargs: dict = {"future": True}

    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if url == "sqlite:///:memory:":
            engine_kwargs["poolclass"] = StaticPool

    eng = create_engine(url, connect_args=connect_args, **engine_kwargs)
    if url.startswith("sqlite"):
        event.listen(eng, "connect", _configure_sqlite_pragmas)
    return eng


engine: Engine = build_engine()
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False,
)


def init_db(target_engine: Engine | None = None) -> None:
    """Create database tables if they do not already exist."""
    # Ensure ORM models are imported and registered on Base.metadata
    from backend.database import models  # noqa: F401

    active_engine = target_engine or engine
    Base.metadata.create_all(bind=active_engine)
    logger.info("Database schema initialized successfully.")


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
