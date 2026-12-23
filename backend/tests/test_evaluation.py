"""Tests for evaluation endpoints and mock/real separation in dashboard stats."""

from __future__ import annotations

import json


def test_model_evaluation_unavailable_when_no_artifacts(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/evaluation/model")
        assert resp.status_code == 200
        body = resp.json()
        assert body["available"] is False
        assert body["classification_metrics"] is None

        cm_resp = client.get("/api/v1/evaluation/confusion-matrix")
        assert cm_resp.status_code == 404


def test_model_evaluation_returns_real_saved_artifacts(test_env):
    eval_dir = test_env["eval_dir"]
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "classification_metrics.json").write_text(
        json.dumps({"evaluated_images": 2, "accuracy": 1.0}), encoding="utf-8"
    )
    (eval_dir / "flagging_metrics.json").write_text(
        json.dumps({"evaluated_images": 2, "precision": 1.0, "recall_sensitivity": 1.0}),
        encoding="utf-8",
    )

    with test_env["make_client"](mock_mode=False) as client:
        resp = client.get("/api/v1/evaluation/model")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is True
    assert body["evaluated_images"] == 2
    assert body["classification_metrics"]["accuracy"] == 1.0


def test_dashboard_excludes_mock_records_by_default(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        client.post(
            "/api/v1/analyze",
            json={
                "image_id": "MRI_001",
                "include_heatmap": False,
                "include_summary": True,
                "include_evaluation": True,
            },
        )
        real_dash = client.get("/api/v1/dashboard/statistics").json()
        assert real_dash["total_dataset_images"] == 4
        assert real_dash["total_analyzed_images"] == 0
        assert real_dash["includes_mock_records"] is False

        with_mock_dash = client.get(
            "/api/v1/dashboard/statistics?include_mock=true"
        ).json()
        assert with_mock_dash["total_analyzed_images"] == 1
        assert with_mock_dash["includes_mock_records"] is True
        assert with_mock_dash["pending_reviews"] == 1

        # Summary evaluations endpoint also separates mock vs real
        eval_real = client.get("/api/v1/evaluation/summaries").json()
        assert eval_real["average_scores"]["count"] == 0
        eval_mock = client.get("/api/v1/evaluation/summaries?include_mock=true").json()
        assert eval_mock["average_scores"]["count"] == 1


def test_model_evaluation_ignores_mock_artifact(test_env):
    eval_dir = test_env["eval_dir"]
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "classification_metrics.json").write_text(
        json.dumps({"evaluated_images": 10, "accuracy": 0.99, "mock": True}),
        encoding="utf-8",
    )
    with test_env["make_client"](mock_mode=False) as client:
        resp = client.get("/api/v1/evaluation/model")
    assert resp.status_code == 200
    assert resp.json()["available"] is False
