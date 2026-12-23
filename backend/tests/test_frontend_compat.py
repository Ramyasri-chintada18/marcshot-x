"""Tests for backward-compatible /api routes matching frontend/src/services/api.js."""

from __future__ import annotations

import json


def test_frontend_scans_empty_returns_empty_list(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/scans")
    assert resp.status_code == 200
    assert resp.json() == []


def test_frontend_scans_and_review_roundtrip(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        analyzed = client.post(
            "/api/v1/analyze",
            json={
                "image_id": "MRI_001",
                "include_heatmap": True,
                "include_summary": True,
                "include_evaluation": True,
            },
        ).json()
        analysis_id = analyzed["analysis"]["analysis_id"]
        orig_summary = analyzed["summary"]["generated_summary"]

        list_resp = client.get("/api/scans")
        assert list_resp.status_code == 200
        scans = list_resp.json()
        assert len(scans) == 1
        scan = scans[0]
        assert scan["id"] == analysis_id
        assert scan["patientId"] == "N/A"
        assert scan["patientName"] == "Unidentified (research dataset)"
        assert scan["mock"] is True
        assert len(scan["probabilities"]) == 4
        assert scan["uncertaintyMethod"] == "1 - prediction_score"
        assert scan["heatmapUrl"] is not None
        assert scan["factualCheckScore"] is not None
        assert "radiologist verification" in scan["disclaimer"].lower()

        single_resp = client.get(f"/api/scans/{analysis_id}")
        assert single_resp.status_code == 200
        assert single_resp.json()["id"] == analysis_id

        # Patch review using frontend payload shape; original summary must stay intact
        patch_resp = client.patch(
            f"/api/scans/{analysis_id}/review",
            json={
                "aiSummary": "Clinician-edited preliminary note pending sign-off.",
                "radiologistNotes": "Reviewed wording.",
                "status": "Approved",
                "flagged": False,
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()
        assert updated["status"] == "Approved"
        assert updated["reviewStatus"] == "accepted"
        assert updated["originalSummary"] == orig_summary
        assert updated["aiSummary"] == "Clinician-edited preliminary note pending sign-off."
        assert updated["radiologistNotes"] == "Reviewed wording."

        # Explicit re-check back to Pending preserves review history
        recheck_resp = client.patch(
            f"/api/scans/{analysis_id}/review",
            json={
                "aiSummary": orig_summary,
                "radiologistNotes": "Needs second look.",
                "status": "Pending",
                "flagged": True,
            },
        )
        assert recheck_resp.status_code == 200
        assert recheck_resp.json()["status"] == "Pending"
        assert recheck_resp.json()["flagged"] is True


def test_frontend_evaluation_returns_empty_lists_when_unavailable(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/evaluation")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is False
    assert body["modelMetrics"] == []
    assert body["perClass"] == []
    assert body["summaryQuality"] == []


def test_frontend_evaluation_formats_real_artifacts(test_env):
    eval_dir = test_env["eval_dir"]
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "classification_metrics.json").write_text(
        json.dumps(
            {
                "evaluated_images": 4,
                "accuracy": 0.75,
                "macro_precision": 0.8,
                "macro_recall": 0.75,
                "macro_f1": 0.76,
                "per_class": {
                    "glioma": {"precision": 0.8, "recall": 0.75, "f1_score": 0.77}
                },
            }
        ),
        encoding="utf-8",
    )
    with test_env["make_client"](mock_mode=False) as client:
        resp = client.get("/api/evaluation")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is True
    assert body["evaluatedImages"] == 4
    assert body["modelMetrics"][0] == {"name": "Accuracy", "value": 75.0}
    assert body["perClass"][0]["label"] == "Glioma"
