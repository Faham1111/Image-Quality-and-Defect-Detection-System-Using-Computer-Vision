"""
Basic backend tests covering the required endpoints and the graceful
handling of invalid/corrupted uploads.

Run:  cd backend && pytest -q
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient

# ensure a clean, isolated SQLite DB + upload dir for the test run
os.environ["DATABASE_URL"] = "sqlite:///./data/test_imagequality.db"
os.environ["UPLOAD_DIR"] = "./test_uploads"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app  # noqa: E402

client = TestClient(app)


def _make_jpeg_bytes(color=(120, 130, 140), size=64) -> bytes:
    img = np.full((size, size, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in ("ok", "degraded")
    assert "model_loaded" in body


def test_analyze_valid_image():
    img_bytes = _make_jpeg_bytes()
    res = client.post(
        "/api/analyze",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert 0 <= body["quality_score"] <= 100
    assert body["quality_label"] in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")
    assert isinstance(body["issues"], list)
    assert "laplacian_var" in body["features"]


def test_analyze_rejects_non_image():
    res = client.post(
        "/api/analyze",
        files={"file": ("not_an_image.jpg", b"this is definitely not an image", "image/jpeg")},
    )
    assert res.status_code == 422


def test_analyze_rejects_bad_content_type():
    res = client.post(
        "/api/analyze",
        files={"file": ("doc.txt", b"hello", "text/plain")},
    )
    assert res.status_code == 400


def test_list_and_get_analysis():
    img_bytes = _make_jpeg_bytes(color=(10, 200, 30))
    created = client.post(
        "/api/analyze",
        files={"file": ("history_test.jpg", img_bytes, "image/jpeg")},
    ).json()

    listed = client.get("/api/analyses?limit=5")
    assert listed.status_code == 200
    assert any(item["id"] == created["id"] for item in listed.json())

    fetched = client.get(f"/api/analyses/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == created["id"]


def test_get_missing_analysis_404():
    res = client.get("/api/analyses/999999")
    assert res.status_code == 404
