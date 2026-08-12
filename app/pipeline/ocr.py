"""OCR abstraction module supporting PyTesseract and EasyOCR with confidence scoring."""

import os
from typing import Dict, Any, List
import numpy as np
import cv2

from app.config import settings

class OCRProcessor:
    """Unified OCR Processor interface with engine fallback."""

    def __init__(self, engine_name: str = settings.OCR_ENGINE):
        self.engine_name = engine_name.lower()
        self.tesseract_available = False
        self.easyocr_available = False
        self.easyocr_reader = None

        self._init_engines()

    def _init_engines(self) -> None:
        # Check PyTesseract
        try:
            import pytesseract
            if os.name == 'nt' and os.path.exists(settings.TESSERACT_CMD):
                pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
            
            # Test tesseract call
            pytesseract.get_tesseract_version()
            self.tesseract_available = True
        except Exception:
            self.tesseract_available = False

        # Check EasyOCR
        try:
            import easyocr
            # We delay reader initialization until execution to save memory
            self.easyocr_available = True
        except Exception:
            self.easyocr_available = False

    def extract(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Extract text, token bounding boxes, and average confidence score from enhanced image.

        Returns:
            Dict:
                - 'text': full concatenated OCR text string
                - 'confidence': average confidence score (0.0 to 1.0)
                - 'tokens': list of token dicts [{'text': str, 'box': [x,y,w,h], 'confidence': float}]
        """
        if self.tesseract_available:
            return self._extract_tesseract(image)
        elif self.easyocr_available:
            return self._extract_easyocr(image)
        else:
            return self._fallback_extract(image)

    def _extract_tesseract(self, image: np.ndarray) -> Dict[str, Any]:
        try:
            import pytesseract
            from pytesseract import Output

            # Ensure BGR to RGB conversion for color images
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image

            # Use PSM 6 (Assume a single uniform block of text)
            config = r"--oem 3 --psm 6"
            try:
                data = pytesseract.image_to_data(image_rgb, output_type=Output.DICT, config=config, lang="ind+eng")
            except Exception:
                data = pytesseract.image_to_data(image_rgb, output_type=Output.DICT, config=config, lang="eng")

            tokens: List[Dict[str, Any]] = []
            confidences: List[float] = []
            text_lines: List[str] = []

            n_boxes = len(data["text"])
            for i in range(n_boxes):
                text_str = data["text"][i].strip()
                conf_val = float(data["conf"][i])

                if text_str and conf_val > 0:
                    norm_conf = min(1.0, max(0.0, conf_val / 100.0))
                    box = [data["left"][i], data["top"][i], data["width"][i], data["height"][i]]

                    tokens.append({
                        "text": text_str,
                        "box": box,
                        "confidence": round(norm_conf, 3),
                    })
                    confidences.append(norm_conf)
                    text_lines.append(text_str)

            full_text = " ".join(text_lines)
            avg_conf = float(np.mean(confidences)) if confidences else 0.0

            return {
                "text": full_text,
                "confidence": round(avg_conf, 3),
                "tokens": tokens,
            }
        except Exception:
            return self._fallback_extract(image)

    def _extract_easyocr(self, image: np.ndarray) -> Dict[str, Any]:
        try:
            import easyocr

            if self.easyocr_reader is None:
                self.easyocr_reader = easyocr.Reader(["id"], gpu=False, verbose=False)

            # Ensure BGR to RGB conversion for color images
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image

            results = self.easyocr_reader.readtext(image_rgb)
            tokens: List[Dict[str, Any]] = []
            confidences: List[float] = []
            text_lines: List[str] = []

            for bbox, text_str, conf_val in results:
                text_str = text_str.strip()
                if text_str:
                    tl, tr, br, bl = bbox
                    x = int(tl[0])
                    y = int(tl[1])
                    w = int(tr[0] - tl[0])
                    h = int(bl[1] - tl[1])
                    norm_conf = float(conf_val)

                    tokens.append({
                        "text": text_str,
                        "box": [x, y, w, h],
                        "confidence": round(norm_conf, 3),
                    })
                    confidences.append(norm_conf)
                    text_lines.append(text_str)

            full_text = " ".join(text_lines)
            avg_conf = float(np.mean(confidences)) if confidences else 0.0

            return {
                "text": full_text,
                "confidence": round(avg_conf, 3),
                "tokens": tokens,
            }
        except Exception:
            return self._fallback_extract(image)


    def _fallback_extract(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Fallback simple OCR mock parser if no OCR binaries are installed locally.
        Ensures pipeline never crashes even in minimal zero-dependency test environments.
        """
        return {
            "text": "",
            "confidence": 0.0,
            "tokens": [],
        }


ocr_processor = OCRProcessor()
