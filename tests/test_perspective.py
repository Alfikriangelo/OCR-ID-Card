"""Unit tests for corner ordering and homography perspective transformation."""

import numpy as np
import pytest
from app.utils.geometry import order_points, calculate_rotation_angle
from app.pipeline.perspective import four_point_transform


def test_corner_ordering_standard():
    """Verify unordered 4 points are deterministically re-ordered to TL, TR, BR, BL."""
    # Unordered corners (TR, BL, TL, BR)
    unordered = np.array([[800, 100], [100, 500], [100, 100], [800, 500]], dtype="float32")
    ordered = order_points(unordered)

    # Expected: TL(100,100), TR(800,100), BR(800,500), BL(100,500)
    assert np.allclose(ordered[0], [100, 100])
    assert np.allclose(ordered[1], [800, 100])
    assert np.allclose(ordered[2], [800, 500])
    assert np.allclose(ordered[3], [100, 500])


def test_rotation_angle_calculation():
    """Verify rotation angle is zero for axis-aligned rectangle."""
    corners = np.array([[100, 100], [500, 100], [500, 300], [100, 300]], dtype="float32")
    angle = calculate_rotation_angle(corners)
    assert abs(angle) < 0.1


def test_four_point_transform_shape():
    """Verify four-point perspective warp outputs deskewed rectangular image."""
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    quad = np.array([[150, 120], [650, 100], [680, 450], [120, 480]], dtype="float32")
    
    warped, rect = four_point_transform(img, quad)
    assert warped is not None
    assert len(warped.shape) == 3
    assert warped.shape[1] > warped.shape[0]  # Width > Height for horizontal business card
