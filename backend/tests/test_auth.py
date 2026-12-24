"""Tests for authentication, Argon2id hashing, JWT, refresh rotation, logout, and reset."""

from __future__ import annotations

from sqlalchemy import select

from backend.database.models import User


def _doctor_payload(hospital_id: int, email: str = "doc1@neuroassist.test", reg: str = "NMC-TEST-001"):
    return {
        "role": "doctor",
        "full_name": "Dr. Test Radiologist",
        "email": email,
        "phone": "+919876543210",
        "password": "StrongPassword@1",
        "confirm_password": "StrongPassword@1",
        "gender": "Female",
        "state": "Telangana",
        "city": "Hyderabad",
        "terms_accepted": True,
        "medical_registration_number": reg,
        "registration_authority": "National Medical Commission",
        "specialization": "Radiologist",
        "hospital_id": hospital_id,
        "qualification": "MBBS, MD",
        "experience_years": 7,
    }


def _patient_payload(hospital_id: int | None = None, email: str = "pat1@neuroassist.test"):
    return {
        "role": "patient",
        "full_name": "Test Patient",
        "email": email,
        "phone": "+919876543211",
        "password": "StrongPassword@1",
        "confirm_password": "StrongPassword@1",
        "gender": "Male",
        "state": "Karnataka",
        "city": "Bengaluru",
        "terms_accepted": True,
        "date_of_birth": "1992-05-14",
        "preferred_hospital_id": hospital_id,
    }


def test_doctor_and_patient_signup_and_password_hashing(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        hospitals = client.get("/api/v1/hospitals").json()["items"]
        assert len(hospitals) == 5
        hid = hospitals[0]["id"]

        # Doctor signup
        doc_resp = client.post("/api/v1/auth/signup", json=_doctor_payload(hid))
        assert doc_resp.status_code == 201
        doc_user = doc_resp.json()["user"]
        assert "password_hash" not in doc_user
        assert doc_user["verification_status"] == "pending"
        assert doc_user["doctor"]["doctor_id"].startswith("NA-DOC-")

        # Patient signup
        pat_resp = client.post("/api/v1/auth/signup", json=_patient_payload(hid))
        assert pat_resp.status_code == 201
        pat_user = pat_resp.json()["user"]
        assert "password_hash" not in pat_user
        assert pat_user["patient"]["patient_id"].startswith("NA-PAT-")

        # Verify Argon2id hash stored in DB (never plaintext)
        with test_env["session_local"]() as db:
            row = db.scalar(select(User).where(User.email == "doc1@neuroassist.test"))
            assert row is not None
            assert row.password_hash.startswith("$argon2id$")
            assert "StrongPassword@1" not in row.password_hash

        # Duplicate email rejected
        dup_resp = client.post("/api/v1/auth/signup", json=_patient_payload(hid))
        assert dup_resp.status_code == 409

        # Super Admin public signup strictly forbidden
        admin_signup = client.post(
            "/api/v1/auth/signup",
            json={**_patient_payload(email="evil@neuroassist.test"), "role": "super_admin"},
        )
        assert admin_signup.status_code == 403


def test_login_role_mismatch_refresh_logout_and_persistence(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        hospitals = client.get("/api/v1/hospitals").json()["items"]
        hid = hospitals[0]["id"]
        assert client.post("/api/v1/auth/signup", json=_patient_payload(hid)).status_code == 201

        # Wrong password rejected
        bad = client.post(
            "/api/v1/auth/login",
            json={
                "role": "patient",
                "email": "pat1@neuroassist.test",
                "password": "WrongPassword@1",
            },
        )
        assert bad.status_code == 401

        # Wrong role dropdown rejected
        mismatch = client.post(
            "/api/v1/auth/login",
            json={
                "role": "doctor",
                "email": "pat1@neuroassist.test",
                "password": "StrongPassword@1",
            },
        )
        assert mismatch.status_code == 403

        # Valid login returns access token & sets HttpOnly refresh cookie
        ok = client.post(
            "/api/v1/auth/login",
            json={
                "role": "patient",
                "email": "pat1@neuroassist.test",
                "password": "StrongPassword@1",
                "remember_me": True,
            },
        )
        assert ok.status_code == 200
        token = ok.json()["access_token"]
        csrf = ok.json()["csrf_token"]
        assert "neuroassist_refresh_token" in client.cookies

        # /auth/me works
        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "pat1@neuroassist.test"

        # Refresh rotates token
        ref = client.post("/api/v1/auth/refresh", headers={"X-CSRF-Token": csrf})
        assert ref.status_code == 200
        new_token = ref.json()["access_token"]
        assert new_token

        # Logout revokes session
        out = client.post("/api/v1/auth/logout")
        assert out.status_code == 200
        me_after = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {new_token}"})
        assert me_after.status_code == 401

    # Simulate backend restart: account persists in SQLite
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client2:
        relogin = client2.post(
            "/api/v1/auth/login",
            json={
                "role": "patient",
                "email": "pat1@neuroassist.test",
                "password": "StrongPassword@1",
            },
        )
        assert relogin.status_code == 200


def test_forgot_and_reset_password_flow(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        assert client.post("/api/v1/auth/signup", json=_patient_payload()).status_code == 201
        forgot = client.post(
            "/api/v1/auth/forgot-password",
            json={"email": "pat1@neuroassist.test"},
        )
        assert forgot.status_code == 200
        reset_token = forgot.json().get("dev_reset_token")
        assert reset_token

        reset = client.post(
            "/api/v1/auth/reset-password",
            json={
                "token": reset_token,
                "new_password": "NewStrongPassword@2",
                "confirm_password": "NewStrongPassword@2",
            },
        )
        assert reset.status_code == 200

        # Old password rejected, new password works
        old_login = client.post(
            "/api/v1/auth/login",
            json={"role": "patient", "email": "pat1@neuroassist.test", "password": "StrongPassword@1"},
        )
        assert old_login.status_code == 401

        new_login = client.post(
            "/api/v1/auth/login",
            json={"role": "patient", "email": "pat1@neuroassist.test", "password": "NewStrongPassword@2"},
        )
        assert new_login.status_code == 200


def test_typed_hospital_name_and_address_signup(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        # Patient signs up typing custom hospital name & address (no dropdown ID)
        pat_resp = client.post(
            "/api/v1/auth/signup",
            json={
                **_patient_payload(hospital_id=None, email="typedpat@neuroassist.test"),
                "hospital_name": "Vizag Neuro Care Center",
                "hospital_address": "12 Beach Road, Vizag, AP 530001",
            },
        )
        assert pat_resp.status_code == 201
        pat_data = pat_resp.json()["user"]["patient"]
        assert pat_data["hospital_name"] == "Vizag Neuro Care Center"
        assert pat_data["hospital_address"] == "12 Beach Road, Vizag, AP 530001"

        # Doctor signs up typing custom hospital name & address -> creates pending hospital + affiliation
        doc_resp = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "doctor",
                "full_name": "Dr. Custom Hospital",
                "email": "typeddoc@neuroassist.test",
                "phone": "+919876543299",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "Andhra Pradesh",
                "city": "Vizag",
                "terms_accepted": True,
                "medical_registration_number": "APMC-2026-888",
                "registration_authority": "APMC",
                "specialization": "Radiologist",
                "qualification": "MBBS, MD",
                "experience_years": 4,
                "hospital_name": "Coastal MRI Institute",
                "hospital_address": "45 MVP Colony, Vizag, AP 530017",
            },
        )
        assert doc_resp.status_code == 201
        doc_data = doc_resp.json()["user"]["doctor"]
        assert doc_data["hospital_name"] == "Coastal MRI Institute"
        assert doc_data["hospital_address"] == "45 MVP Colony, Vizag, AP 530017"
        assert len(doc_data["affiliations"]) == 1
        assert doc_data["affiliations"][0]["hospital"]["verification_status"] == "pending"


def test_patient_phone_login_and_file_uploads(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True) as client:
        # Signup patient 1 & patient 2
        p1 = client.post("/api/v1/auth/signup", json=_patient_payload(email="ph1@neuroassist.test"))
        assert p1.status_code == 201
        p2_payload = {**_patient_payload(email="ph2@neuroassist.test"), "phone": "+919876543222"}
        assert client.post("/api/v1/auth/signup", json=p2_payload).status_code == 201

        # Patient 1 logs in using ONLY mobile number (10-digit suffix) + password
        login_phone = client.post(
            "/api/v1/auth/login",
            json={
                "role": "patient",
                "identifier": "9876543211",
                "password": "StrongPassword@1",
            },
        )
        assert login_phone.status_code == 200
        h1 = {"Authorization": f"Bearer {login_phone.json()['access_token']}"}

        # Patient 1 uploads a valid MRI PNG -> auto-runs AI analysis & generates text summary + heatmap
        import io
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(110, 110, 110)).save(buf, format="PNG")
        buf.seek(0)

        up = client.post(
            "/api/v1/patients/uploads",
            files={"file": ("brain_scan.png", buf.getvalue(), "image/png")},
            data={"upload_type": "mri_scan", "title": "Prior Brain MRI", "notes": "Dec scan"},
            headers=h1,
        )
        assert up.status_code == 201
        upload_obj = up.json()["upload"]
        uid = upload_obj["id"]
        assert upload_obj["analysis_status"] == "completed"
        # Section 18 clinical safety: patients MUST NOT receive raw unapproved AI text,
        # tumor scores, or internal Grad-CAM heatmaps directly.
        assert "ai_summary" not in upload_obj
        assert "predicted_class" not in upload_obj
        assert "heatmap_url" not in upload_obj
        assert upload_obj["needs_rereview_mock"] is True
        assert upload_obj["examination_status"]

        # Listed & own file downloadable by Patient 1, while doctor-only /analyze & /heatmap are blocked (403)
        listed = client.get("/api/v1/patients/uploads", headers=h1).json()["items"]
        assert len(listed) == 1
        assert listed[0]["title"] == "Prior Brain MRI"
        assert client.get(f"/api/v1/patients/uploads/{uid}/file", headers=h1).status_code == 200
        assert client.get(f"/api/v1/patients/uploads/{uid}/heatmap", headers=h1).status_code == 403
        assert client.post(f"/api/v1/patients/uploads/{uid}/analyze", headers=h1).status_code == 403

        # Patient 2 CANNOT access heatmap, file, re-analyze, or delete Patient 1's upload
        l2 = client.post(
            "/api/v1/auth/login",
            json={"role": "patient", "identifier": "ph2@neuroassist.test", "password": "StrongPassword@1"},
        )
        h2 = {"Authorization": f"Bearer {l2.json()['access_token']}"}
        assert client.get(f"/api/v1/patients/uploads/{uid}/file", headers=h2).status_code == 403
        assert client.get(f"/api/v1/patients/uploads/{uid}/heatmap", headers=h2).status_code == 403
        assert client.post(f"/api/v1/patients/uploads/{uid}/analyze", headers=h2).status_code == 403
        assert client.delete(f"/api/v1/patients/uploads/{uid}", headers=h2).status_code == 403

        # Patient 1 deletes own upload cleanly
        assert client.delete(f"/api/v1/patients/uploads/{uid}", headers=h1).status_code == 200
