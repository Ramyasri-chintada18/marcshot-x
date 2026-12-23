"""Tests for dataset image listing, filtering, serving, and security validation."""

from __future__ import annotations


def test_list_images_excludes_ground_truth_labels(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/images?page=1&page_size=10")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 4
    assert body["dataset_ready"] is True
    for item in body["items"]:
        assert "label" not in item
        assert "ground_truth" not in item
        assert item["file_url"].startswith("/api/v1/images/")


def test_filter_images_by_split_and_pagination(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/images?dataset_split=test&page=1&page_size=1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert body["total_pages"] == 2
    assert len(body["items"]) == 1
    assert body["items"][0]["dataset_split"] == "test"


def test_get_image_file_returns_png(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/images/MRI_001/file")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"


def test_invalid_image_id_rejected(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/images/bad..id")
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "invalid_input"

        resp_missing = client.get("/api/v1/images/MRI_DOES_NOT_EXIST")
        assert resp_missing.status_code == 404


def test_dataset_statistics(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/dataset/statistics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_images"] == 4
    assert body["splits"]["test"] == 2
    assert "patient-level identifiers" in body["limitation"]


def test_mock_placeholder_image_does_not_pollute_dataset(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        pred = client.post("/api/v1/predict", json={"image_id": "DEMO_FAKE_99"})
        assert pred.status_code == 200
        assert pred.json()["mock"] is True

        images_resp = client.get("/api/v1/images")
        ids = [item["image_id"] for item in images_resp.json()["items"]]
        assert "DEMO_FAKE_99" not in ids

        detail_resp = client.get("/api/v1/images/DEMO_FAKE_99")
        assert detail_resp.status_code == 404

        stats = client.get("/api/v1/dataset/statistics").json()
        assert "mock" not in stats["splits"]
        assert stats["total_images"] == 4


def test_auto_derived_image_ids_avoid_collision_and_label_leak():
    from backend.services.image_service import ImageService

    id1 = ImageService._derive_image_id({}, "raw/glioma/1.png", "test", 1)
    id2 = ImageService._derive_image_id({}, "raw/meningioma/1.png", "test", 2)
    assert id1 != id2
    assert "glioma" not in id1.lower()
    assert "meningioma" not in id2.lower()


def test_val_split_normalized_to_validation(test_env):
    with test_env["make_client"](mock_mode=True) as client:
        resp = client.get("/api/v1/images?dataset_split=val")
    assert resp.status_code == 200
    body = resp.json()
    assert body["dataset_split"] == "validation"
    assert body["total"] == 1
