"""Integration and API scenario tests for full scanning pipeline."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.pipeline.pipeline import pipeline

client = TestClient(app)

def test_api_health_endpoint():
    """Verify GET /health returns HTTP 200 and readiness status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "opencv_version" in data
    assert "cpp_engine" in data

def test_api_process_valid_card_image():
    """Verify POST /process handles multipart image upload successfully."""
    # Synthetic white rectangle on dark background
    img = np.full((600, 800, 3), (30, 30, 30), dtype=np.uint8)
    cv2.rectangle(img, (150, 100), (650, 400), (240, 240, 240), -1)

    _, encoded = cv2.imencode(".jpg", img)
    response = client.post(
        "/process",
        files={"file": ("test_card.jpg", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["document_detected"] is True
    assert "processing_time_ms" in data
    assert "timings" in data

def test_pipeline_failure_case():
    """Verify pipeline handles scene without document gracefully without crashing."""
    blank = np.full((600, 800, 3), (30, 30, 30), dtype=np.uint8)
    res = pipeline.process_image(blank, debug=False)
    
    assert res.success is False
    assert res.document_detected is False
    assert res.error is not None
    assert res.error.code == "DOCUMENT_NOT_FOUND"
