"""Image visualization and debug output saver utilities."""

from pathlib import Path
import cv2
import numpy as np


def draw_quad_overlay(
    image: np.ndarray, corners: np.ndarray, title: str = "Detected Document", confidence: float = 1.0
) -> np.ndarray:
    """Draw quad boundary, corner dots, labels, and confidence score on image copy."""
    overlay = image.copy()
    pts = np.int32(corners).reshape((-1, 1, 2))

    # Draw filled semi-transparent polygon
    mask = image.copy()
    cv2.fillPoly(mask, [pts], (0, 255, 0))
    cv2.addWeighted(mask, 0.25, overlay, 0.75, 0, overlay)

    # Draw thick boundary line
    cv2.polylines(overlay, [pts], isClosed=True, color=(0, 255, 0), thickness=3)

    # Draw corner dots and indices
    colors = [(0, 0, 255), (0, 255, 255), (255, 0, 0), (255, 0, 255)]  # TL, TR, BR, BL
    corner_labels = ["TL", "TR", "BR", "BL"]

    for i, (pt, label) in enumerate(zip(corners, corner_labels)):
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(overlay, (x, y), 8, colors[i], -1)
        cv2.circle(overlay, (x, y), 10, (255, 255, 255), 2)
        cv2.putText(
            overlay,
            f"{label} ({x},{y})",
            (x + 10, y - 10 if y > 30 else y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            f"{label} ({x},{y})",
            (x + 10, y - 10 if y > 30 else y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colors[i],
            1,
        )

    # Header text
    header = f"{title} | Conf: {confidence:.2f}"
    cv2.putText(overlay, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(overlay, header, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    return overlay


def draw_ocr_overlay(image: np.ndarray, tokens: list[dict]) -> np.ndarray:
    """
    Draw OCR bounding boxes and text overlays onto document image.
    tokens format: [{'text': str, 'box': [x, y, w, h], 'confidence': float}, ...]
    """
    if len(image.shape) == 2:
        overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        overlay = image.copy()

    for token in tokens:
        text = token.get("text", "").strip()
        box = token.get("box")
        conf = token.get("confidence", 0.0)

        if not text or not box:
            continue

        x, y, w, h = box
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), 1)
        cv2.putText(
            overlay,
            f"{text} ({conf:.0%})",
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 100, 255),
            1,
        )

    return overlay


def save_debug_image(image: np.ndarray, step_name: str, output_dir: Path, prefix: str = "") -> Path:
    """Save debug image with explicit formatting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{prefix}_{step_name}.jpg" if prefix else f"{step_name}.jpg"
    file_path = output_dir / filename
    cv2.imwrite(str(file_path), image)
    return file_path
