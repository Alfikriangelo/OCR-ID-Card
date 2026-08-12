"""Geometry utilities for corner ordering, distance, angles, and transformations."""

import math
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order 4 corner points in standard order:
    [0]: Top-Left
    [1]: Top-Right
    [2]: Bottom-Right
    [3]: Bottom-Left

    Args:
        pts: (4, 2) array of floating point (x, y) coordinates.

    Returns:
        (4, 2) numpy array of ordered float coordinates.
    """
    pts = np.asarray(pts, dtype="float32").reshape((4, 2))
    rect = np.zeros((4, 2), dtype="float32")

    # Top-left has smallest sum, bottom-right has largest sum
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    # Top-right has smallest difference (y - x), bottom-left has largest difference (y - x)
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    return rect


def euclidean_distance(p1: tuple[float, float] | np.ndarray, p2: tuple[float, float] | np.ndarray) -> float:
    """Calculate 2D Euclidean distance between two points."""
    return float(math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def calculate_quad_dimensions(rect: np.ndarray) -> tuple[float, float]:
    """
    Calculate maximum width and height for a 4-point ordered rectangle.

    Args:
        rect: (4, 2) array ordered (TL, TR, BR, BL)

    Returns:
        (width, height)
    """
    (tl, tr, br, bl) = rect

    # Width: max of top width and bottom width
    width_top = euclidean_distance(tl, tr)
    width_bottom = euclidean_distance(bl, br)
    max_width = max(width_top, width_bottom)

    # Height: max of left height and right height
    height_left = euclidean_distance(tl, bl)
    height_right = euclidean_distance(tr, br)
    max_height = max(height_left, height_right)

    return max_width, max_height


def calculate_rotation_angle(rect: np.ndarray) -> float:
    """
    Calculate rotation skew angle in degrees relative to horizontal axis.

    Args:
        rect: (4, 2) ordered corners (TL, TR, BR, BL)

    Returns:
        Angle in degrees (negative for counter-clockwise, positive for clockwise).
    """
    (tl, tr, _, _) = rect
    dx = tr[0] - tl[0]
    dy = tr[1] - tl[1]
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad)
    return float(angle_deg)


def quad_orthogonality_score(rect: np.ndarray) -> float:
    """
    Calculate orthogonality score for a quad.
    Ideal rectangle corners are 90 degrees.
    Returns score between 0.0 (poor/distorted) and 1.0 (perfect rectangle).
    """
    (tl, tr, br, bl) = rect
    corners = [tl, tr, br, bl]
    total_dev = 0.0

    for i in range(4):
        p0 = corners[i - 1]
        p1 = corners[i]
        p2 = corners[(i + 1) % 4]

        v1 = (p0[0] - p1[0], p0[1] - p1[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])

        len1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2)
        len2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2)

        if len1 == 0 or len2 == 0:
            return 0.0

        dot = v1[0] * v2[0] + v1[1] * v2[1]
        cos_angle = max(-1.0, min(1.0, dot / (len1 * len2)))
        angle_deg = math.degrees(math.acos(cos_angle))

        # Deviation from 90 degrees
        total_dev += abs(angle_deg - 90.0)

    # Mean deviation out of 90
    mean_dev = total_dev / 4.0
    score = max(0.0, 1.0 - (mean_dev / 45.0))
    return float(score)
