"""End-to-End Smart Document Scanner & OCR Pipeline Orchestrator."""

import time
from pathlib import Path
from typing import Union, Optional
import cv2
import numpy as np

from app.config import settings
from app.models.schemas import (
    ProcessResponse,
    ImageDimensions,
    PipelineTimings,
    ExtractedFields,
    ErrorDetail,
)
from app.pipeline.detector import detect_document
from app.pipeline.perspective import four_point_transform
from app.pipeline.enhancement import enhance_for_ocr
from app.pipeline.ocr import ocr_processor
from app.pipeline.extractor import extractor
from app.utils.image_utils import draw_quad_overlay, draw_ocr_overlay, save_debug_image


class DocumentScannerPipeline:
    """Master Pipeline connecting CV detection, perspective warp, enhancement, OCR, and extraction."""

    def process_image(
        self,
        image_input: Union[str, Path, np.ndarray],
        debug: bool = True,
        output_prefix: str = "",
    ) -> ProcessResponse:
        """
        Process single image through complete document scanning and OCR pipeline.

        Args:
            image_input: File path string, Path object, or raw BGR numpy array
            debug: Save 01_original .. 07_ocr_overlay debug images if True
            output_prefix: Prefix for output debug files

        Returns:
            ProcessResponse Pydantic payload
        """
        start_total = time.perf_counter()

        # 1. Load and Validate Image
        image = self._load_image(image_input)
        if image is None:
            return ProcessResponse(
                success=False,
                document_detected=False,
                processing_time_ms=round((time.perf_counter() - start_total) * 1000, 2),
                error=ErrorDetail(
                    code="INVALID_IMAGE",
                    message="Failed to read or decode input image payload.",
                ),
            )

        h_orig, w_orig = image.shape[:2]
        if h_orig < 50 or w_orig < 50:
            return ProcessResponse(
                success=False,
                document_detected=False,
                processing_time_ms=round((time.perf_counter() - start_total) * 1000, 2),
                error=ErrorDetail(
                    code="IMAGE_TOO_SMALL",
                    message=f"Image dimensions ({w_orig}x{h_orig}) below minimum threshold.",
                ),
            )

        if debug:
            save_debug_image(image, "01_original", settings.DEBUG_DIR, output_prefix)

        # 2. Stage 1: Document Detection
        start_det = time.perf_counter()
        det_result = detect_document(image)
        det_ms = (time.perf_counter() - start_det) * 1000

        if debug:
            save_debug_image(det_result["edges"], "02_edges", settings.DEBUG_DIR, output_prefix)
            save_debug_image(det_result["contours_img"], "03_contours", settings.DEBUG_DIR, output_prefix)

        if not det_result["detected"] or det_result["corners"] is None:
            total_ms = (time.perf_counter() - start_total) * 1000
            return ProcessResponse(
                success=False,
                document_detected=False,
                rotation_angle=0.0,
                processing_time_ms=round(total_ms, 2),
                ocr_confidence=0.0,
                image=ImageDimensions(width=w_orig, height=h_orig),
                error=ErrorDetail(
                    code="DOCUMENT_NOT_FOUND",
                    message="No document-like rectangular boundary detected in frame.",
                ),
            )

        corners = det_result["corners"]
        conf = det_result["confidence"]
        rot_angle = det_result["rotation_angle"]

        if debug:
            det_overlay = draw_quad_overlay(image, corners, title="Business Card", confidence=conf)
            save_debug_image(det_overlay, "04_document_detected", settings.DEBUG_DIR, output_prefix)

        # 3. Stage 2: Perspective Correction
        start_persp = time.perf_counter()
        warped_img, _ = four_point_transform(image, corners)
        persp_ms = (time.perf_counter() - start_persp) * 1000

        # Standardize the warped image resolution for optimal speed and accuracy
        vh, vw = warped_img.shape[:2]
        orig_max = max(vh, vw)
        if orig_max < 1000:
            target_max_dim = 1000
        elif orig_max > 2000:
            target_max_dim = 2000
        else:
            target_max_dim = orig_max

        if orig_max != target_max_dim:
            scale_factor = target_max_dim / float(orig_max)
            new_w, new_h = int(vw * scale_factor), int(vh * scale_factor)
            warped_img = cv2.resize(warped_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        if debug:
            save_debug_image(warped_img, "05_corrected", settings.DEBUG_DIR, output_prefix)


        # Save processed top-down image
        proc_path = settings.PROCESSED_DIR / f"{output_prefix}_deskewed.jpg" if output_prefix else settings.PROCESSED_DIR / "deskewed.jpg"
        cv2.imwrite(str(proc_path), warped_img)

        # 4. Stage 3: Image Enhancement (always convert to grayscale and apply CLAHE for high text contrast)
        start_enh = time.perf_counter()
        enhanced_img, _ = enhance_for_ocr(
            warped_img,
            grayscale=True,
            denoise=True,
            contrast=True,
            sharpen=True
        )

        enh_ms = (time.perf_counter() - start_enh) * 1000

        if debug:
            save_debug_image(enhanced_img, "06_enhanced", settings.DEBUG_DIR, output_prefix)

        # 5. Stage 4: OCR Processing
        start_ocr = time.perf_counter()
        ocr_res = ocr_processor.extract(enhanced_img)
        ocr_ms = (time.perf_counter() - start_ocr) * 1000

        if debug and ocr_res.get("tokens"):
            ocr_overlay = draw_ocr_overlay(enhanced_img, ocr_res["tokens"])
            save_debug_image(ocr_overlay, "07_ocr_overlay", settings.DEBUG_DIR, output_prefix)

        # 6. Stage 5: Structured Field Extraction
        fields = extractor.extract_fields(ocr_res)

        total_ms = (time.perf_counter() - start_total) * 1000

        timings = PipelineTimings(
            detection_ms=round(det_ms, 2),
            perspective_ms=round(persp_ms, 2),
            enhancement_ms=round(enh_ms, 2),
            ocr_ms=round(ocr_ms, 2),
            total_ms=round(total_ms, 2),
        )

        return ProcessResponse(
            success=True,
            document_detected=True,
            document_type="business_card",
            rotation_angle=rot_angle,
            processing_time_ms=round(total_ms, 2),
            ocr_confidence=round(ocr_res.get("confidence", 0.0), 2),
            image=ImageDimensions(width=w_orig, height=h_orig),
            fields=fields,
            timings=timings,
        )

    def _load_image(self, image_input: Union[str, Path, np.ndarray]) -> Optional[np.ndarray]:
        """Utility image loader supporting file paths or raw arrays."""
        if isinstance(image_input, np.ndarray):
            return image_input
        elif isinstance(image_input, (str, Path)):
            path_str = str(image_input)
            if not Path(path_str).exists():
                return None
            return cv2.imread(path_str)
        return None


pipeline = DocumentScannerPipeline()
