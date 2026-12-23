"""Tests for GET /api/v1/health endpoint and startup resilience."""

from __future__ import annotations


def test_health_endpoint_mock_mode(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["app_name"] == "NeuroAssist AI"
    assert body["mock_mode"] is True
    assert body["database"]["available"] is True
    assert "radiologist verification" in body["disclaimer"].lower()


def test_health_endpoint_real_mode_missing_weights_does_not_crash(test_env):
    with test_env["make_client"](mock_mode=False) as client:
        resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["mock_mode"] is False
    assert body["model"]["available"] is False


def test_root_info_endpoint(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["app_name"] == "NeuroAssist AI"
    assert body["docs"] == "/docs"
    assert body["health"] == "/api/v1/health"
