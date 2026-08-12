"""Unit tests for pre-OCR image quality metrics and enhancement filters."""

import numpy as np
from app.utils.metrics import calculate_blur_laplacian, calculate_brightness, calculate_rms_contrast
from app.pipeline.enhancement import enhance_for_ocr


def test_quality_metrics():
    """Verify quality metric functions (blur, brightness, contrast)."""
    gray = np.full((100, 100), 128, dtype=np.uint8)
    assert calculate_brightness(gray) == 128.0
    assert calculate_rms_contrast(gray) == 0.0

    # Add gradient for contrast
    gray[:, :50] = 0
    assert calculate_rms_contrast(gray) > 0.0


def test_enhancement_pipeline_output():
    """Verify enhancement pipeline returns single channel 8-bit image and metrics dict."""
    bgr = np.random.randint(0, 256, (200, 300, 3), dtype=np.uint8)
    enhanced, metrics = enhance_for_ocr(bgr, grayscale=True, denoise=True, contrast=True, sharpen=True)

    assert len(enhanced.shape) == 2
    assert enhanced.dtype == np.uint8
    assert "blur_laplacian" in metrics
    assert "brightness" in metrics
    assert "rms_contrast" in metrics
