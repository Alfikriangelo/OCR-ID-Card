"""Bridge module connecting Python pipeline with high-performance C++ scoring engine."""

import sys
import ctypes
from pathlib import Path
import numpy as np

from app.config import settings
from app.utils.geometry import quad_orthogonality_score

class CPPScoringBridge:
    """CTypes bridge to native C++ geometry scoring library."""

    def __init__(self, lib_dir: Path = settings.CPP_LIB_DIR):
        self.lib_path = self._resolve_lib_path(lib_dir)
        self.cpp_lib = None
        self.is_native_loaded = False
        self._load_library()

    def _resolve_lib_path(self, lib_dir: Path) -> Path:
        filename = "doc_scoring.dll" if sys.platform == "win32" else "doc_scoring.so"
        return lib_dir / filename

    def _load_library(self) -> None:
        if self.lib_path.exists():
            try:
                self.cpp_lib = ctypes.CDLL(str(self.lib_path))
                
                # Bind calculate_candidate_score
                self.cpp_lib.calculate_candidate_score.argtypes = [
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                    ctypes.c_double,
                ]
                self.cpp_lib.calculate_candidate_score.restype = ctypes.c_double

                # Bind calculate_orthogonality
                self.cpp_lib.calculate_orthogonality.argtypes = [
                    ctypes.POINTER(ctypes.c_double)
                ]
                self.cpp_lib.calculate_orthogonality.restype = ctypes.c_double

                self.is_native_loaded = True
            except Exception as e:
                self.is_native_loaded = False

    def score_candidate(
        self,
        corners: np.ndarray,
        contour_area: float,
        img_width: float,
        img_height: float,
        ideal_aspect_ratio: float = settings.ASPECT_RATIO_IDEAL,
    ) -> float:
        """
        Compute candidate score via native C++ library if available, else Python fallback.
        """
        corners_flat = corners.astype(np.float64).flatten()
        if len(corners_flat) != 8:
            return 0.0

        if self.is_native_loaded and self.cpp_lib:
            c_corners = (ctypes.c_double * 8)(*corners_flat)
            return float(
                self.cpp_lib.calculate_candidate_score(
                    c_corners,
                    float(contour_area),
                    float(img_width),
                    float(img_height),
                    float(ideal_aspect_ratio),
                )
            )

        # Pure Python fallback
        return self._python_score_candidate(
            corners, contour_area, img_width, img_height, ideal_aspect_ratio
        )

    def _python_score_candidate(
        self,
        corners: np.ndarray,
        contour_area: float,
        img_width: float,
        img_height: float,
        ideal_aspect_ratio: float,
    ) -> float:
        """Pure Python fallback for candidate scoring."""
        (tl, tr, br, bl) = corners
        w1 = np.linalg.norm(tr - tl)
        w2 = np.linalg.norm(br - bl)
        h1 = np.linalg.norm(bl - tl)
        h2 = np.linalg.norm(br - tr)

        avg_w = (w1 + w2) / 2.0
        avg_h = (h1 + h2) / 2.0

        if avg_w <= 0 or avg_h <= 0:
            return 0.0

        current_aspect = max(avg_w, avg_h) / min(avg_w, avg_h)
        aspect_diff = abs(current_aspect - ideal_aspect_ratio)
        aspect_score = max(0.0, 1.0 - (aspect_diff / ideal_aspect_ratio))

        quad_area = avg_w * avg_h
        rectangularity = min(1.0, contour_area / quad_area) if quad_area > 0 else 0.0
        ortho_score = quad_orthogonality_score(corners)

        frame_area = img_width * img_height
        relative_area = contour_area / frame_area
        area_score = (
            max(0.0, 1.0 - abs(relative_area - 0.35))
            if 0.05 <= relative_area <= 0.95
            else 0.0
        )

        total_score = (
            (0.35 * aspect_score)
            + (0.30 * ortho_score)
            + (0.20 * rectangularity)
            + (0.15 * area_score)
        )
        return float(max(0.0, min(1.0, total_score)))


cpp_bridge = CPPScoringBridge()
