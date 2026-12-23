"""Tests for demo hospital seeding, listing, registration requests, and approval."""

from __future__ import annotations


def test_demo_hospitals_seeded_and_public_dropdown(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        resp = client.get("/api/v1/hospitals")
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 5
        assert all(h["is_demo"] is True for h in items)
        assert all(h["verification_status"] == "verified" for h in items)


def test_hospital_registration_pending_until_admin_approves(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        payload = {
            "hospital_name": "Metro Neuro Demo Institute",
            "registration_number": "REG-METRO-9001",
            "hospital_type": "Multispeciality Hospital",
            "address": "123 Demo Street",
            "city": "Pune",
            "state": "Maharashtra",
            "pin_code": "411001",
            "phone": "+919999900001",
            "email": "admin@metroneuro.test",
        }
        reg = client.post("/api/v1/hospitals/register", json=payload)
        assert reg.status_code == 201
        hosp = reg.json()["hospital"]
        assert hosp["verification_status"] == "pending"

        # Duplicate registration number rejected
        assert client.post("/api/v1/hospitals/register", json=payload).status_code == 409

        # Not visible in public dropdown until approved
        public_ids = [h["id"] for h in client.get("/api/v1/hospitals").json()["items"]]
        assert hosp["id"] not in public_ids

        # Login as Super Admin and approve
        admin_login = client.post(
            "/api/v1/auth/login",
            json={
                "role": "super_admin",
                "email": "admin@neuroassist.test",
                "password": "AdminPass@123!",
            },
        )
        assert admin_login.status_code == 200
        admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

        approve = client.patch(
            f"/api/v1/admin/hospitals/{hosp['id']}/approve",
            json={"verification_status": "verified", "is_active": True},
            headers=admin_headers,
        )
        assert approve.status_code == 200
        assert approve.json()["hospital"]["verification_status"] == "verified"

        # Now visible in public dropdown
        public_ids_after = [h["id"] for h in client.get("/api/v1/hospitals").json()["items"]]
        assert hosp["id"] in public_ids_after
