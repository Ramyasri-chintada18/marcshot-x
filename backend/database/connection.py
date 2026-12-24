"""SQLAlchemy database connection, session lifecycle, and safe SQLite migrations."""

from __future__ import annotations

import logging
from typing import Dict, Generator, List, Tuple

from sqlalchemy import Engine, create_engine, event, text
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


def _apply_sqlite_migrations(target_engine: Engine) -> None:
    """Safely add newly introduced nullable columns to existing SQLite tables.

    Never drops tables or deletes existing rows.
    """
    if not str(target_engine.url).startswith("sqlite"):
        return

    additive_columns: Dict[str, List[Tuple[str, str]]] = {
        "analysis_results": [
            ("hospital_id", "INTEGER REFERENCES hospitals(id) ON DELETE SET NULL"),
            ("patient_id", "INTEGER REFERENCES patients(id) ON DELETE SET NULL"),
            ("doctor_id", "INTEGER REFERENCES doctors(id) ON DELETE SET NULL"),
            ("workflow_status", "VARCHAR(64) NOT NULL DEFAULT 'MRI_SUBMITTED'"),
            ("re_review_required", "BOOLEAN NOT NULL DEFAULT 0"),
            ("last_error", "TEXT"),
        ],
        "ai_summaries": [
            ("provider", "VARCHAR(64)"),
            ("summary_version", "INTEGER NOT NULL DEFAULT 1"),
            ("output_source", "VARCHAR(32) NOT NULL DEFAULT 'MOCK'"),
            ("generation_status", "VARCHAR(32) NOT NULL DEFAULT 'completed'"),
            ("processing_duration_ms", "FLOAT"),
            ("request_ref", "VARCHAR(128)"),
            ("error_message", "TEXT"),
        ],
        "summary_evaluations": [
            ("judge_provider", "VARCHAR(64)"),
            ("judge_model", "VARCHAR(128)"),
            ("evaluation_explanation", "TEXT"),
            ("factual_errors", "JSON"),
            ("hallucination_warnings", "JSON"),
            ("quality_gate_status", "VARCHAR(32)"),
        ],
        "human_reviews": [
            ("reviewer_user_id", "INTEGER REFERENCES users(id) ON DELETE SET NULL"),
            ("hospital_id", "INTEGER REFERENCES hospitals(id) ON DELETE SET NULL"),
            ("summary_id", "VARCHAR(64)"),
            ("evaluation_id", "VARCHAR(64)"),
            ("observations", "TEXT"),
            ("impression", "TEXT"),
            ("recommendations", "TEXT"),
            ("follow_up_instructions", "TEXT"),
            ("approved_at", "DATETIME"),
        ],
        "doctors": [
            ("hospital_name", "VARCHAR(200)"),
            ("hospital_address", "TEXT"),
        ],
        "patients": [
            ("hospital_name", "VARCHAR(200)"),
            ("hospital_address", "TEXT"),
        ],
        "patient_uploads": [
            ("analysis_status", "VARCHAR(32) NOT NULL DEFAULT 'not_analyzed'"),
            ("predicted_class", "VARCHAR(64)"),
            ("confidence_score", "FLOAT"),
            ("tumor_score", "FLOAT"),
            ("flagged", "BOOLEAN"),
            ("class_scores", "JSON"),
            ("ai_summary", "TEXT"),
            ("is_mock", "BOOLEAN NOT NULL DEFAULT 0"),
            ("heatmap_path", "VARCHAR(512)"),
            ("analysis_id", "VARCHAR(64) REFERENCES analysis_results(analysis_id) ON DELETE SET NULL"),
            ("sent_to_hospital_id", "INTEGER REFERENCES hospitals(id) ON DELETE SET NULL"),
            ("analyzed_at", "DATETIME"),
        ],
    }

    with target_engine.begin() as conn:
        for table_name, columns in additive_columns.items():
            table_exists = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name=:name"),
                {"name": table_name},
            ).fetchone()
            if not table_exists:
                continue
            existing_cols = {
                row[1]
                for row in conn.execute(text(f"PRAGMA table_info({table_name})")).fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing_cols:
                    logger.info(
                        "Migrating SQLite table %s: adding column %s",
                        table_name,
                        col_name,
                    )
                    conn.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")
                    )


def init_db(target_engine: Engine | None = None) -> None:
    """Create missing database tables and apply safe additive migrations."""
    from backend.database import models  # noqa: F401

    active_engine = target_engine or engine
    Base.metadata.create_all(bind=active_engine)
    _apply_sqlite_migrations(active_engine)
    logger.info("Database schema initialized successfully.")


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
