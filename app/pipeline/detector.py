"""Robust Document Detector with multi-strategy edge detection and pre-cropped fallback."""

from typing import Optional, Dict, Any, List
import cv2
import numpy as np

from app.config import settings
from app.utils.geometry import order_points, calculate_rotation_angle
from app.pipeline.cpp_bridge import cpp_bridge


def approximate_contour(contour: np.ndarray, epsilon_ratio: float = settings.APPROX_POLY_EPSILON) -> np.ndarray:
    """Approximate contour to polygon curve."""
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon_ratio * peri, True)
    return approx


def compute_adaptive_canny(blurred: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Calculate dynamic Canny thresholds based on image median pixel intensity."""
    v = np.median(blurred)
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(blurred, lower, upper)


def detect_document(image: np.ndarray) -> Dict[str, Any]:
    """
    Detect document quadrilateral in input image using multi-strategy edge processing.
    Handles crisp, rotated, low light, noisy, shadow, blurred, and pre-cropped inputs.
    """
    h_orig, w_orig = image.shape[:2]

    # 1. Uniform scale resize for speed
    scale = 1.0
    max_dim = settings.MAX_IMAGE_DIMENSION
    if max(h_orig, w_orig) > max_dim:
        scale = max_dim / float(max(h_orig, w_orig))
        proc_w, proc_h = int(w_orig * scale), int(h_orig * scale)
        proc_img = cv2.resize(image, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
    else:
        proc_img = image.copy()
        proc_h, proc_w = h_orig, w_orig

    # 2. Grayscale & CLAHE contrast boost pre-pass
    gray = cv2.cvtColor(proc_img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray_boosted = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray_boosted, settings.GAUSSIAN_BLUR_KERNEL, 0)

    # 3. Multi-strategy Edge Map Generation
    edges_canny = compute_adaptive_canny(blurred)

    kernel_grad = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges_grad = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, kernel_grad)
    _, edges_grad_thresh = cv2.threshold(edges_grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    combined_edges = cv2.bitwise_or(edges_canny, edges_grad_thresh)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    morph_edges = cv2.morphologyEx(combined_edges, cv2.MORPH_CLOSE, kernel_close)

    # 4. Contour Extraction
    contours, _ = cv2.findContours(morph_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    contours_img = proc_img.copy()
    cv2.drawContours(contours_img, contours, -1, (0, 255, 255), 1)

    candidates: List[Dict[str, Any]] = []

    # 5. Candidate Strategy 1: Polygon Approximation (approxPolyDP)
    for c in contours:
        area = cv2.contourArea(c)
        rel_area = area / float(proc_h * proc_w)

        if rel_area < settings.MIN_CONTOUR_AREA_RATIO or rel_area > settings.MAX_CONTOUR_AREA_RATIO:
            continue

        approx = approximate_contour(c, settings.APPROX_POLY_EPSILON)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts_scaled = approx.reshape((4, 2)).astype("float32")
            pts_orig = pts_scaled / scale if scale != 1.0 else pts_scaled
            ordered_corners = order_points(pts_orig)

            score = cpp_bridge.score_candidate(
                ordered_corners,
                contour_area=area / (scale * scale),
                img_width=w_orig,
                img_height=h_orig,
                ideal_aspect_ratio=settings.ASPECT_RATIO_IDEAL,
            )

            if score > 0.18:
                rot_angle = calculate_rotation_angle(ordered_corners)
                candidates.append(
                    {
                        "corners": ordered_corners,
                        "confidence": score,
                        "rotation_angle": rot_angle,
                    }
                )

    # 6. Candidate Strategy 2: Pre-cropped Card Image Fallback (Aspect Ratio ~1.585)
    img_aspect = float(w_orig) / float(h_orig) if w_orig > h_orig else float(h_orig) / float(w_orig)
    if 1.35 <= img_aspect <= 1.85:
        frame_corners = np.array(
            [[0, 0], [w_orig - 1, 0], [w_orig - 1, h_orig - 1], [0, h_orig - 1]],
            dtype="float32",
        )
        ordered_frame = order_points(frame_corners)
        candidates.append(
            {
                "corners": ordered_frame,
                "confidence": 0.90,
                "rotation_angle": 0.0,
            }
        )

    # 7. Select Candidate with Highest Confidence Score
    if candidates:
        best_candidate = max(candidates, key=lambda x: x["confidence"])
        return {
            "detected": True,
            "corners": best_candidate["corners"],
            "rotation_angle": round(best_candidate["rotation_angle"], 2),
            "confidence": round(best_candidate["confidence"], 3),
            "edges": morph_edges,
            "contours_img": contours_img,
        }

    return {
        "detected": False,
        "corners": None,
        "rotation_angle": 0.0,
        "confidence": 0.0,
        "edges": morph_edges,
        "contours_img": contours_img,
    }
