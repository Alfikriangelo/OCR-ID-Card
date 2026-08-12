"""Unit tests for document candidate detection and contour scoring."""

import cv2
import numpy as np
from app.pipeline.detector import detect_document, approximate_contour


def test_approximate_contour():
    """Verify polygon approximation converts 4-point rectangle contour into 4 vertices."""
    # Create simple rectangle contour
    pts = np.array([[[100, 100]], [[500, 100]], [[500, 300]], [[100, 300]]], dtype=np.int32)
    approx = approximate_contour(pts)
    assert len(approx) == 4


def test_detect_document_synthetic_rectangle():
    """Verify document detector successfully identifies white card on dark background."""
    bg = np.full((600, 800, 3), (30, 30, 30), dtype=np.uint8)
    # Draw white card rectangle
    cv2.rectangle(bg, (150, 100), (650, 400), (240, 240, 240), -1)

    result = detect_document(bg)
    assert result["detected"] is True
    assert result["corners"] is not None
    assert result["confidence"] > 0.5


def test_detect_document_blank_scene():
    """Verify detector handles scene with no document gracefully."""
    bg = np.full((600, 800, 3), (30, 30, 30), dtype=np.uint8)
    result = detect_document(bg)
    assert result["detected"] is False
    assert result["corners"] is None
