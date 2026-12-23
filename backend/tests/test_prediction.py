"""Tests for prediction, full analysis pipeline, heatmaps, and missing weights."""

from __future__ import annotations


def test_predict_mock_mode_sets_mock_flag(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.post("/api/v1/predict", json={"image_id": "MRI_001"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mock"] is True
    assert body["image_id"] == "MRI_001"
    assert body["review_status"] == "pending"
    assert set(body["class_scores"].keys()) == {
        "glioma",
        "meningioma",
        "notumor",
        "pituitary",
    }
    assert "label" not in body
    assert "radiologist verification" in body["disclaimer"].lower()


def test_predict_real_mode_returns_503_when_weights_missing(test_env):
    with test_env["make_client"](mock_mode=False) as client:
        resp = client.post("/api/v1/predict", json={"image_id": "MRI_001"})
    assert resp.status_code == 503
    body = resp.json()
    assert body["error"]["code"] == "model_unavailable"


def test_full_analyze_pipeline_and_heatmap_mock_mode(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.post(
            "/api/v1/analyze",
            json={
                "image_id": "MRI_001",
                "include_heatmap": True,
                "include_summary": True,
                "include_evaluation": True,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["mock"] is True
        analysis_id = body["analysis"]["analysis_id"]
        assert body["analysis"]["review_status"] == "pending"
        assert body["summary"] is not None
        assert body["evaluation"] is not None
        assert body["evaluation"]["max_score"] == 25
        assert body["evaluation"]["manual_review_required"] is True

        heatmap_resp = client.get(f"/api/v1/heatmaps/{analysis_id}")
        assert heatmap_resp.status_code == 200
        assert heatmap_resp.headers["content-type"] == "image/png"

        detail_resp = client.get(f"/api/v1/analyses/{analysis_id}")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["analysis"]["analysis_id"] == analysis_id

        # Verify JSON artifacts persisted to isolated outputs directories
        pred_file = test_env["tmp_path"] / "predictions" / f"{analysis_id}.json"
        sum_id = body["summary"]["summary_id"]
        sum_file = test_env["tmp_path"] / "summaries" / f"{sum_id}.json"
        assert pred_file.is_file()
        assert sum_file.is_file()


def test_predict_rejects_traversal_image_id(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.post("/api/v1/predict", json={"image_id": "../secret"})
    assert resp.status_code == 400
