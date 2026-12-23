"""Tests for summary generation, LLM-as-Judge evaluation, and LLM failure handling."""

from __future__ import annotations

from backend.utils.exceptions import ExternalServiceError


def test_generate_and_evaluate_summary_mock_mode(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        pred = client.post("/api/v1/predict", json={"image_id": "MRI_001"}).json()
        analysis_id = pred["analysis_id"]

        sum_resp = client.post(
            "/api/v1/summaries/generate", json={"analysis_id": analysis_id}
        )
        assert sum_resp.status_code == 201
        sum_body = sum_resp.json()
        assert sum_body["mock"] is True
        assert "radiologist" in sum_body["generated_summary"].lower()

        get_resp = client.get(f"/api/v1/summaries/{sum_body['summary_id']}")
        assert get_resp.status_code == 200

        eval_resp = client.post(
            "/api/v1/summaries/evaluate",
            json={"summary_id": sum_body["summary_id"]},
        )
        assert eval_resp.status_code == 201
        eval_body = eval_resp.json()
        assert eval_body["mock"] is True
        assert eval_body["max_score"] == 25
        assert eval_body["manual_review_required"] is True
        assert 0 <= eval_body["total_score"] <= 25


def test_llm_api_failure_returns_502_or_503(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        pred = client.post("/api/v1/predict", json={"image_id": "MRI_001"}).json()
        analysis_id = pred["analysis_id"]

        # Switch service to non-mock behavior and simulate LLM failure
        client.app.state.summary_service.settings.mock_mode = False
        client.app.state.summary_service._summary_fn = lambda _payload: (
            _ for _ in ()
        ).throw(ExternalServiceError("LLM quota exceeded", status_code=429, error_code="llm_rate_limited"))

        # Insert a non-mock analysis record check by flipping mock flag directly via DB
        with test_env["session_local"]() as db:
            from backend.database.models import AnalysisResult

            rec = db.get(AnalysisResult, analysis_id)
            rec.is_mock = False
            db.commit()

        resp = client.post(
            "/api/v1/summaries/generate", json={"analysis_id": analysis_id}
        )
        assert resp.status_code == 429
        assert resp.json()["error"]["code"] == "llm_rate_limited"


def test_deterministic_factual_checks_catch_hallucinated_score(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        svc = client.app.state.summary_service
        payload = {
            "predicted_class": "glioma",
            "prediction_score": 0.92,
            "tumor_score": 0.99,
            "class_scores": {
                "glioma": 0.92,
                "meningioma": 0.04,
                "notumor": 0.01,
                "pituitary": 0.03,
            },
        }
        good_summary = (
            "Preliminary model prediction suggests glioma (score 0.92), "
            "tumor score 0.99. Mandatory radiologist verification required."
        )
        good_res = svc.run_deterministic_factual_checks(good_summary, payload)
        assert good_res["passed_deterministic_checks"] is True

        bad_summary = (
            "Preliminary model prediction suggests glioma (score 0.92) and "
            "another hallucinated score 0.44. Mandatory radiologist verification required."
        )
        bad_res = svc.run_deterministic_factual_checks(bad_summary, payload)
        assert bad_res["passed_deterministic_checks"] is False
        assert any("0.44" in c for c in bad_res["unsupported_claims"])


def test_timeout_does_not_block_executor(test_env):
    import time
    from backend.utils.exceptions import ExternalServiceError

    with test_env["make_client"](mock_mode=True) as client:
        svc = client.app.state.summary_service
        svc.settings.llm_timeout_seconds = 0.2
        start = time.perf_counter()
        try:
            svc._run_with_timeout(lambda: time.sleep(1.5), stage="slow_llm")
            assert False, "Expected ExternalServiceError timeout"
        except ExternalServiceError as exc:
            elapsed = time.perf_counter() - start
            assert exc.status_code == 504
            assert elapsed < 0.8


def test_real_mode_rejects_summary_generation_for_mock_analysis(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        pred = client.post("/api/v1/predict", json={"image_id": "MRI_001"}).json()
        client.app.state.summary_service.settings.mock_mode = False
        resp = client.post(
            "/api/v1/summaries/generate", json={"analysis_id": pred["analysis_id"]}
        )
        assert resp.status_code == 400
