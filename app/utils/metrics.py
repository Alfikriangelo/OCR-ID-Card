"""Image quality assessment utilities (blur, contrast, brightness)."""

import cv2
import numpy as np


def calculate_blur_laplacian(image: np.ndarray) -> float:
    """
    Calculate image focus/sharpness using Laplacian variance.
    Higher values indicate sharper image, lower values indicate blur.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def calculate_brightness(image: np.ndarray) -> float:
    """Calculate mean pixel intensity (brightness) of grayscale image."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(np.mean(gray))


def calculate_rms_contrast(image: np.ndarray) -> float:
    """Calculate Root Mean Square (RMS) contrast of grayscale image."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(gray.std())
