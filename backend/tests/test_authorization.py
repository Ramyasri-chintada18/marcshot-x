"""Tests for RBAC, doctor verification gate, hospital isolation, consent, and audit logs."""

from __future__ import annotations


def _login(client, role: str, email: str, password: str, hospital_id: int | None = None):
    resp = client.post(
        "/api/v1/auth/login",
        json={
            "role": role,
            "email": email,
            "password": password,
            "hospital_id": hospital_id,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["access_token"], resp.json()["user"]


def test_full_multi_hospital_authorization_and_isolation(test_env):
    with test_env["make_client"](enforce_auth_on_mri_routes=True, mock_mode=True) as client:
        hospitals = client.get("/api/v1/hospitals").json()["items"]
        hosp_a = hospitals[0]["id"]
        hosp_b = hospitals[1]["id"]

        # Unauthenticated calls rejected
        assert client.get("/api/v1/analyses").status_code == 401
        assert client.get("/api/scans").status_code == 401
        assert client.get("/api/v1/admin/users").status_code == 401

        # Register Doctor A (Hospital A), Doctor B (Hospital B), and Patient 1
        doc_a_resp = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "doctor",
                "full_name": "Dr. Alpha",
                "email": "alpha@hospa.test",
                "phone": "+919000000001",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "TS",
                "city": "Hyderabad",
                "terms_accepted": True,
                "medical_registration_number": "NMC-A-001",
                "registration_authority": "NMC",
                "specialization": "Radiologist",
                "hospital_id": hosp_a,
                "qualification": "MD",
                "experience_years": 8,
            },
        )
        doc_a_id = doc_a_resp.json()["user"]["doctor"]["id"]

        doc_b_resp = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "doctor",
                "full_name": "Dr. Beta",
                "email": "beta@hospb.test",
                "phone": "+919000000002",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "KA",
                "city": "Bengaluru",
                "terms_accepted": True,
                "medical_registration_number": "NMC-B-002",
                "registration_authority": "NMC",
                "specialization": "Neurologist",
                "hospital_id": hosp_b,
                "qualification": "DM",
                "experience_years": 5,
            },
        )
        doc_b_id = doc_b_resp.json()["user"]["doctor"]["id"]

        pat_resp = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "patient",
                "full_name": "Patient One",
                "email": "p1@patient.test",
                "phone": "+919000000003",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "TS",
                "city": "Hyderabad",
                "terms_accepted": True,
                "date_of_birth": "1990-01-01",
                "preferred_hospital_id": hosp_a,
            },
        )
        pat_profile_id = pat_resp.json()["user"]["patient"]["id"]

        # Unverified doctor CANNOT access clinical endpoints
        unver_token, _ = _login(client, "doctor", "alpha@hospa.test", "StrongPassword@1", hosp_a)
        assert (
            client.post(
                "/api/v1/analyze",
                json={"image_id": "MRI_001"},
                headers={"Authorization": f"Bearer {unver_token}"},
            ).status_code
            == 403
        )

        # Admin verifies both doctors
        admin_token, _ = _login(client, "super_admin", "admin@neuroassist.test", "AdminPass@123!")
        admin_h = {"Authorization": f"Bearer {admin_token}"}
        assert (
            client.patch(
                f"/api/v1/admin/doctors/{doc_a_id}/verify",
                json={"verification_status": "verified", "approve_affiliations": True},
                headers=admin_h,
            ).status_code
            == 200
        )
        assert (
            client.patch(
                f"/api/v1/admin/doctors/{doc_b_id}/verify",
                json={"verification_status": "verified", "approve_affiliations": True},
                headers=admin_h,
            ).status_code
            == 200
        )

        # Doctor A logs into Hospital A and creates an analysis for Patient One
        tok_a, _ = _login(client, "doctor", "alpha@hospa.test", "StrongPassword@1", hosp_a)
        h_a = {"Authorization": f"Bearer {tok_a}"}
        analyzed = client.post(
            "/api/v1/analyze",
            json={
                "image_id": "MRI_001",
                "patient_id": pat_profile_id,
                "include_heatmap": True,
                "include_summary": True,
                "include_evaluation": True,
            },
            headers=h_a,
        )
        assert analyzed.status_code == 201
        anl_id = analyzed.json()["analysis"]["analysis_id"]

        # Doctor B at Hospital B CANNOT access Hospital A's analysis
        tok_b, _ = _login(client, "doctor", "beta@hospb.test", "StrongPassword@1", hosp_b)
        h_b = {"Authorization": f"Bearer {tok_b}"}
        assert client.get(f"/api/v1/analyses/{anl_id}", headers=h_b).status_code == 403
        assert client.get(f"/api/scans/{anl_id}", headers=h_b).status_code == 403
        assert client.get(f"/api/v1/heatmaps/{anl_id}", headers=h_b).status_code == 403

        # Doctor B CANNOT switch into unauthorized Hospital A
        assert (
            client.post(
                "/api/v1/auth/switch-hospital",
                json={"hospital_id": hosp_a},
                headers=h_b,
            ).status_code
            == 403
        )

        # Super Admin CANNOT access private MRI images or clinical analyses
        assert client.get(f"/api/v1/analyses/{anl_id}", headers=admin_h).status_code == 403
        assert client.get("/api/v1/images/MRI_001/file", headers=admin_h).status_code == 403

        # Patient cannot access doctor AI endpoints
        tok_p, _ = _login(client, "patient", "p1@patient.test", "StrongPassword@1")
        h_p = {"Authorization": f"Bearer {tok_p}"}
        assert client.post("/api/v1/analyze", json={"image_id": "MRI_001"}, headers=h_p).status_code == 403

        # Pending report hides unapproved AI summary from patient
        pending_reports = client.get("/api/v1/patients/reports", headers=h_p).json()["items"]
        assert len(pending_reports) == 1
        assert pending_reports[0]["is_approved"] is False
        assert pending_reports[0]["approved_summary"] is None

        # Doctor A approves the report
        rev = client.post(
            "/api/v1/reviews",
            json={
                "analysis_id": anl_id,
                "review_status": "accepted",
                "reviewer_comments": "Follow up in 2 weeks.",
            },
            headers=h_a,
        )
        assert rev.status_code == 201

        # Strict clinical safety: mock-mode reports cannot be published/downloaded as verified real-model reports
        approved_reports = client.get("/api/v1/patients/reports", headers=h_p).json()["items"]
        assert approved_reports[0]["is_approved"] is False
        assert approved_reports[0]["re_review_required"] is True
        assert approved_reports[0]["report_status"] == "Re-review Required"
        dl = client.get(f"/api/v1/patients/reports/{anl_id}/download", headers=h_p)
        assert dl.status_code == 403

        # Patient grants & revokes cross-hospital consent
        grant = client.post(
            "/api/v1/patients/consents",
            json={"hospital_id": hosp_b, "expires_in_days": 30},
            headers=h_p,
        )
        assert grant.status_code == 201
        cid = grant.json()["consent"]["id"]
        assert client.delete(f"/api/v1/patients/consents/{cid}", headers=h_p).status_code == 200

        # Audit logs recorded sensitive actions
        audit = client.get("/api/v1/admin/audit-logs", headers=admin_h)
        assert audit.status_code == 200
        actions = {entry["action"] for entry in audit.json()["items"]}
        assert "user_signup" in actions
        assert "mri_analysis_created" in actions
        assert "review_submitted" in actions
        assert "patient_consent_granted" in actions
        assert "patient_consent_revoked" in actions


def test_patient_upload_sent_to_doctor_dashboard_and_approved(test_env):
    import io
    from PIL import Image

    with test_env["make_client"](enforce_auth_on_mri_routes=True, mock_mode=True) as client:
        hospitals = client.get("/api/v1/hospitals").json()["items"]
        hosp_a = hospitals[0]["id"]
        hosp_b = hospitals[1]["id"]

        # Register & verify Doctor A (Hospital A) and Doctor B (Hospital B)
        doc_a = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "doctor",
                "full_name": "Dr. Review A",
                "email": "revs_a@hospa.test",
                "phone": "+919000001001",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "TS",
                "city": "Hyderabad",
                "terms_accepted": True,
                "medical_registration_number": "NMC-REV-A",
                "registration_authority": "NMC",
                "specialization": "Radiologist",
                "hospital_id": hosp_a,
                "qualification": "MD",
                "experience_years": 9,
            },
        ).json()["user"]["doctor"]["id"]

        doc_b = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "doctor",
                "full_name": "Dr. Review B",
                "email": "revs_b@hospb.test",
                "phone": "+919000001002",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "KA",
                "city": "Bengaluru",
                "terms_accepted": True,
                "medical_registration_number": "NMC-REV-B",
                "registration_authority": "NMC",
                "specialization": "Neurologist",
                "hospital_id": hosp_b,
                "qualification": "DM",
                "experience_years": 5,
            },
        ).json()["user"]["doctor"]["id"]

        admin_tok, _ = _login(client, "super_admin", "admin@neuroassist.test", "AdminPass@123!")
        admin_h = {"Authorization": f"Bearer {admin_tok}"}
        client.patch(
            f"/api/v1/admin/doctors/{doc_a}/verify",
            json={"verification_status": "verified", "approve_affiliations": True},
            headers=admin_h,
        )
        client.patch(
            f"/api/v1/admin/doctors/{doc_b}/verify",
            json={"verification_status": "verified", "approve_affiliations": True},
            headers=admin_h,
        )

        # Register patient with no preferred hospital
        pat_signup = client.post(
            "/api/v1/auth/signup",
            json={
                "role": "patient",
                "full_name": "Akshaya Test",
                "email": "akshaya@pat.test",
                "phone": "+919000001003",
                "password": "StrongPassword@1",
                "confirm_password": "StrongPassword@1",
                "state": "AP",
                "city": "Vizag",
                "terms_accepted": True,
                "date_of_birth": "2000-01-01",
            },
        )
        assert pat_signup.status_code == 201
        tok_p, _ = _login(client, "patient", "akshaya@pat.test", "StrongPassword@1")
        h_p = {"Authorization": f"Bearer {tok_p}"}

        # Patient uploads MRI PNG -> auto-analyzed
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(140, 140, 140)).save(buf, format="PNG")
        up = client.post(
            "/api/v1/patients/uploads",
            files={"file": ("patient_mri.png", buf.getvalue(), "image/png")},
            data={"upload_type": "mri_scan", "title": "My Brain MRI"},
            headers=h_p,
        )
        assert up.status_code == 201
        upload_id = up.json()["upload"]["id"]

        # Patient sends scan to Hospital A for doctor approval
        send = client.post(
            f"/api/v1/patients/uploads/{upload_id}/send-for-review",
            json={"hospital_id": hosp_a},
            headers=h_p,
        )
        assert send.status_code == 200
        sent_upload = send.json()["upload"]
        analysis_id = sent_upload["analysis_id"]
        assert analysis_id is not None
        assert sent_upload["sent_to_hospital_id"] == hosp_a

        # Doctor A sees the scan, patient name, AI summary, image file, and heatmap
        tok_a, _ = _login(client, "doctor", "revs_a@hospa.test", "StrongPassword@1", hosp_a)
        h_a = {"Authorization": f"Bearer {tok_a}"}
        scans_a = client.get("/api/scans", headers=h_a).json()
        assert len(scans_a) == 1
        assert scans_a[0]["id"] == analysis_id
        assert scans_a[0]["patientName"] == "Akshaya Test"
        assert scans_a[0]["aiSummary"]
        assert client.get(f"/api/v1/images/{scans_a[0]['imageId']}/file", headers=h_a).status_code == 200
        assert client.get(f"/api/v1/heatmaps/{analysis_id}", headers=h_a).status_code == 200

        # Doctor B at Hospital B CANNOT see it (403)
        tok_b, _ = _login(client, "doctor", "revs_b@hospb.test", "StrongPassword@1", hosp_b)
        h_b = {"Authorization": f"Bearer {tok_b}"}
        assert client.get("/api/scans", headers=h_b).json() == []
        assert client.get(f"/api/v1/images/{scans_a[0]['imageId']}/file", headers=h_b).status_code == 403

        # Doctor A approves the report
        rev = client.patch(
            f"/api/scans/{analysis_id}/review",
            json={"status": "Approved", "radiologistNotes": "Reviewed and approved.", "flagged": False},
            headers=h_a,
        )
        assert rev.status_code == 200

        # Strict clinical safety: mock AI report is flagged RE_REVIEW_REQUIRED instead of verified approval
        reps = client.get("/api/v1/patients/reports", headers=h_p).json()["items"]
        assert len(reps) == 1
        assert reps[0]["is_approved"] is False
        assert reps[0]["re_review_required"] is True
        assert reps[0]["report_status"] == "Re-review Required"
