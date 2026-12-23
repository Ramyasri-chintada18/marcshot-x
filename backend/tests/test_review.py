"""Tests for radiologist human review workflow and original summary preservation."""

from __future__ import annotations


def test_review_workflow_preserves_original_summary(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        analyzed = client.post(
            "/api/v1/analyze",
            json={
                "image_id": "MRI_001",
                "include_heatmap": False,
                "include_summary": True,
                "include_evaluation": False,
            },
        ).json()
        analysis_id = analyzed["analysis"]["analysis_id"]
        original_summary = analyzed["summary"]["generated_summary"]

        # Corrected review without corrected_summary should fail 400
        bad_resp = client.post(
            "/api/v1/reviews",
            json={"analysis_id": analysis_id, "review_status": "corrected"},
        )
        assert bad_resp.status_code == 400

        # Submit valid corrected review
        rev_resp = client.post(
            "/api/v1/reviews",
            json={
                "analysis_id": analysis_id,
                "review_status": "corrected",
                "corrected_summary": "Radiologist-edited preliminary observation pending full review.",
                "reviewer_comments": "Reworded for clarity.",
            },
        )
        assert rev_resp.status_code == 201
        rev_body = rev_resp.json()
        assert rev_body["original_summary"] == original_summary
        assert rev_body["corrected_summary"].startswith("Radiologist-edited")
        assert rev_body["review_status"] == "corrected"

        # Original AI summary in DB stays untouched
        sum_check = client.get(
            f"/api/v1/summaries/{analyzed['summary']['summary_id']}"
        ).json()
        assert sum_check["generated_summary"] == original_summary

        # Fetch review history and single review
        hist_resp = client.get(f"/api/v1/reviews?analysis_id={analysis_id}")
        assert hist_resp.status_code == 200
        assert hist_resp.json()["total"] == 1

        single_resp = client.get(f"/api/v1/reviews/{rev_body['review_id']}")
        assert single_resp.status_code == 200
        assert single_resp.json()["review_id"] == rev_body["review_id"]

        # Analysis status updated to corrected
        anl_resp = client.get(f"/api/v1/analyses/{analysis_id}").json()
        assert anl_resp["analysis"]["review_status"] == "corrected"
