"""CLI initialization script to seed demo hospitals and the initial Super Admin.

Usage:
    python -m backend.scripts.init_auth
"""

from __future__ import annotations

from backend.config import get_settings
from backend.database.connection import SessionLocal, init_db
from backend.services.hospital_service import seed_demo_hospitals
from backend.services.user_service import ensure_initial_super_admin


def main() -> None:
    settings = get_settings()
    init_db()
    with SessionLocal() as db:
        seeded = seed_demo_hospitals(db) if settings.seed_demo_hospitals else 0
        admin = ensure_initial_super_admin(db, settings)
        print(f"Demo hospitals seeded (new): {seeded}")
        if admin:
            print(f"Super Admin ready: {admin.email} (id={admin.id}, role={admin.role})")
        else:
            print("Super Admin skipped: set ADMIN_EMAIL and ADMIN_PASSWORD in backend/.env")


if __name__ == "__main__":
    main()
