"""Application configuration parameters and default settings."""

import os
from pathlib import Path
from dataclasses import dataclass, field

BASE_DIR = Path(__file__).resolve().parent.parent

@dataclass
class Settings:
    """Configurable settings for the Smart Document Scanner pipeline."""

    # Processing limits
    MAX_IMAGE_DIMENSION: int = 1280
    MIN_CONTOUR_AREA_RATIO: float = 0.015
    MAX_CONTOUR_AREA_RATIO: float = 0.98


    # Document Aspect Ratio (E-KTP / ID Card standard: 85.6mm x 53.98mm = ~1.585)
    ASPECT_RATIO_MIN: float = 1.2
    ASPECT_RATIO_MAX: float = 2.2
    ASPECT_RATIO_IDEAL: float = 1.585


    # Image Processing Defaults
    GAUSSIAN_BLUR_KERNEL: tuple[int, int] = (5, 5)
    CANNY_THRESH_LOW: int = 50
    CANNY_THRESH_HIGH: int = 150
    APPROX_POLY_EPSILON: float = 0.02

    # Image Quality Thresholds
    BLUR_THRESHOLD_LAPLACIAN: float = 80.0
    MIN_BRIGHTNESS: float = 40.0
    MAX_BRIGHTNESS: float = 230.0

    # Directory Paths
    OUTPUT_DIR: Path = BASE_DIR / "outputs"
    DEBUG_DIR: Path = BASE_DIR / "outputs" / "debug"
    PROCESSED_DIR: Path = BASE_DIR / "outputs" / "processed"
    JSON_DIR: Path = BASE_DIR / "outputs" / "json"
    DATASET_DIR: Path = BASE_DIR / "dataset"
    CPP_LIB_DIR: Path = BASE_DIR / "cpp" / "build"

    # OCR Defaults
    OCR_ENGINE: str = "tesseract"  # Options: 'tesseract', 'easyocr'
    TESSERACT_CMD: str = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

    # App Info
    APP_NAME: str = "Smart Document Scanner & OCR Service"
    APP_VERSION: str = "1.0.0"

    def setup_directories(self) -> None:
        """Ensure all required output directories exist."""
        for path in [self.OUTPUT_DIR, self.DEBUG_DIR, self.PROCESSED_DIR, self.JSON_DIR, self.DATASET_DIR]:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.setup_directories()
