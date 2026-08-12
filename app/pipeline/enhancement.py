"""Image enhancement module tailored specifically for OCR optimization."""

import cv2
import numpy as np
from app.utils.metrics import calculate_blur_laplacian, calculate_brightness, calculate_rms_contrast


def enhance_for_ocr(
    image: np.ndarray,
    grayscale: bool = True,
    denoise: bool = True,
    contrast: bool = True,
    sharpen: bool = True,
    threshold: bool = False,
    morphology: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Apply pre-OCR enhancement pipeline.

    Args:
        image: Input document image (deskewed top-down view BGR or Gray)
        grayscale: Convert to 8-bit single channel
        denoise: Apply bilateral filtering to preserve text edges while smoothing background noise
        contrast: Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        sharpen: Apply Unsharp Masking filter
        threshold: Apply Otsu adaptive binarization (optional, good for high-contrast OCR engines)
        morphology: Apply light morphological dilation to connect broken text strokes

    Returns:
        (enhanced_image, image_quality_metrics)
    """
    # 1. Grayscale
    if grayscale and len(image.shape) == 3:
        current = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        current = image.copy()

    # Calculate initial quality metrics
    blur_score = calculate_blur_laplacian(current)
    brightness_val = calculate_brightness(current)
    contrast_val = calculate_rms_contrast(current)

    # 2. Denoising (Bilateral filter maintains crisp character edges)
    if denoise:
        current = cv2.bilateralFilter(current, d=5, sigmaColor=50, sigmaSpace=50)

    # 3. Contrast Boost via CLAHE
    if contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        current = clahe.apply(current)

    # 4. Sharpening via Unsharp Masking
    if sharpen:
        gaussian_blur = cv2.GaussianBlur(current, (0, 0), 3)
        current = cv2.addWeighted(current, 1.5, gaussian_blur, -0.5, 0)

    # 5. Optional Adaptive Thresholding / Binarization
    if threshold:
        current = cv2.adaptiveThreshold(
            current, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
        )

    # 6. Optional Morphological Operations
    if morphology:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        current = cv2.morphologyEx(current, cv2.MORPH_CLOSE, kernel)

    metrics = {
        "blur_laplacian": round(blur_score, 2),
        "brightness": round(brightness_val, 2),
        "rms_contrast": round(contrast_val, 2),
    }

    return current, metrics
