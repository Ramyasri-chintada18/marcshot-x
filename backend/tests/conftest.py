"""Shared pytest fixtures providing isolated SQLite DB and temporary datasets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Tuple

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.orm import sessionmaker

from backend.config import Settings
from backend.database import connection as db_connection
from backend.database.connection import Base, build_engine
from backend.main import create_app


def _create_synthetic_dataset(root: Path) -> Tuple[Path, Path]:
    """Create a tiny temporary synthetic image dataset + CSV manifest for testing."""
    dataset_dir = root / "dataset"
    splits_dir = dataset_dir / "splits"
    for split in ("train", "validation", "test"):
        (dataset_dir / "raw" / "glioma").mkdir(parents=True, exist_ok=True)
        (dataset_dir / "raw" / "notumor").mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    rows_by_split: Dict[str, list] = {"train": [], "validation": [], "test": []}
    specs = [
        ("MRI_001", "raw/glioma/mri_001.png", "glioma", "test"),
        ("MRI_002", "raw/notumor/mri_002.png", "notumor", "test"),
        ("MRI_003", "raw/glioma/mri_003.png", "glioma", "train"),
        ("MRI_004", "raw/notumor/mri_004.png", "notumor", "validation"),
    ]
    for image_id, rel_path, label, split in specs:
        full = dataset_dir / rel_path
        Image.new("RGB", (64, 64), color=(120, 120, 120)).save(full, format="PNG")
        rows_by_split[split].append((image_id, str(full), label, split))

    for split, rows in rows_by_split.items():
        csv_path = splits_dir / f"{split}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["image_id", "filepath", "label", "split"])
            writer.writerows(rows)

    return dataset_dir, splits_dir


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build an isolated SQLite database and app factory for each test."""
    db_file = tmp_path / "test_neuroassist.db"
    test_db_url = f"sqlite:///{db_file.as_posix()}"
    dataset_dir, _ = _create_synthetic_dataset(tmp_path)
    eval_dir = tmp_path / "evaluation_results"
    heatmaps_dir = tmp_path / "heatmaps"
    preds_dir = tmp_path / "predictions"
    summaries_dir = tmp_path / "summaries"
    missing_model = tmp_path / "missing_brain_mri_model.pth"

    test_engine = build_engine(test_db_url)
    test_session_local = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=test_engine,
        expire_on_commit=False,
    )
    Base.metadata.create_all(bind=test_engine)

    monkeypatch.setattr(db_connection, "engine", test_engine)
    monkeypatch.setattr(db_connection, "SessionLocal", test_session_local)
    from backend import main as main_module

    monkeypatch.setattr(main_module, "SessionLocal", test_session_local)

    def _override_get_db():
        db = test_session_local()
        try:
            yield db
        finally:
            db.close()

    def _make_client(
        *,
        mock_mode: bool = True,
        enforce_auth_on_mri_routes: bool = False,
        admin_email: str = "admin@neuroassist.test",
        admin_password: str = "AdminPass@123!",
        jwt_secret_key: str = "test-secret-key-for-pytest-jwt-signing-only-123456",
    ) -> TestClient:
        cfg = Settings(
            app_env="testing",
            database_url=test_db_url,
            dataset_path=str(dataset_dir),
            dataset_manifest_path=str(tmp_path / "nonexistent_manifest.csv"),
            model_path=str(missing_model),
            heatmaps_output_dir=str(heatmaps_dir),
            predictions_output_dir=str(preds_dir),
            summaries_output_dir=str(summaries_dir),
            evaluation_results_dir=str(eval_dir),
            mock_mode=mock_mode,
            enforce_auth_on_mri_routes=enforce_auth_on_mri_routes,
            admin_email=admin_email,
            admin_password=admin_password,
            jwt_secret_key=jwt_secret_key,
            seed_demo_hospitals=True,
            gemini_api_key="",
            gemini_model="",
        )
        app = create_app(custom_settings=cfg)
        app.dependency_overrides[db_connection.get_db] = _override_get_db
        return TestClient(app)

    yield {
        "make_client": _make_client,
        "tmp_path": tmp_path,
        "eval_dir": eval_dir,
        "dataset_dir": dataset_dir,
        "heatmaps_dir": heatmaps_dir,
        "session_local": test_session_local,
    }

    test_engine.dispose()
