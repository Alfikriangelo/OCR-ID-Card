"""Perspective correction and 4-point homography transform module."""

import cv2
import numpy as np
from app.utils.geometry import order_points, calculate_quad_dimensions


def four_point_transform(image: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform 4-point homography perspective warp to obtain deskewed top-down view.

    Args:
        image: Original input image (BGR or Grayscale)
        pts: (4, 2) array of quadrilateral corner coordinates

    Returns:
        (warped_image, ordered_corners)
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # Expand corners slightly outward (2.5%) relative to quad center to preserve top headers
    center = np.mean(rect, axis=0)
    expanded_rect = rect + (rect - center) * 0.025
    rect = order_points(expanded_rect)

    # Determine maximum output width and height
    max_width, max_height = calculate_quad_dimensions(rect)

    dst_w = int(max_width)
    dst_h = int(max_height)

    # Destination point mapping: TL -> (0,0), TR -> (w-1, 0), BR -> (w-1, h-1), BL -> (0, h-1)
    dst = np.array(
        [
            [0, 0],
            [dst_w - 1, 0],
            [dst_w - 1, dst_h - 1],
            [0, dst_h - 1],
        ],
        dtype="float32",
    )

    # Compute Perspective Transformation Matrix & Warp
    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image, matrix, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    # Normalize orientation if height > width (business card is horizontal)
    if warped.shape[0] > warped.shape[1]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)

    return warped, rect
