"""FastAPI router defining REST API endpoints for single image and batch document scanning."""

import cv2
import numpy as np
from pathlib import Path
from fastapi import APIRouter, File, UploadFile, Query, HTTPException, status
from fastapi.responses import JSONResponse


from app.config import settings
from app.models.schemas import ProcessResponse, BatchProcessSummary, ErrorDetail
from app.pipeline.pipeline import pipeline
from app.pipeline.cpp_bridge import cpp_bridge
from app.pipeline.ocr import ocr_processor

router = APIRouter()

@router.get(
    "/health",
    summary="Health and Engine Readiness Check",
    tags=["System Status"],
)
async def health_check():
    """Return health status, system metadata, and component status."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "opencv_version": cv2.__version__,
        "cpp_engine": {
            "loaded": cpp_bridge.is_native_loaded,
            "library_path": str(cpp_bridge.lib_path),
        },
        "ocr_engine": {
            "tesseract_available": ocr_processor.tesseract_available,
            "easyocr_available": ocr_processor.easyocr_available,
        },
    }

@router.post(
    "/process",
    response_model=ProcessResponse,
    summary="Process Document Image",
    description="Accepts single document image payload, performs document detection, perspective deskewing, enhancement, OCR, and structured extraction.",
    tags=["Scanner Pipeline"],
)
async def process_document(
    file: UploadFile = File(...),
    debug: bool = Query(True, description="Save 01..07 debug visualizer step images"),
):
    """Multipart file upload process endpoint."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be a valid image format (JPEG, PNG, WEBP).",
        )

    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ProcessResponse(
                    success=False,
                    document_detected=False,
                    processing_time_ms=0.0,
                    error=ErrorDetail(
                        code="CORRUPTED_IMAGE",
                        message="Unable to decode image byte array.",
                    ),
                ).model_dump(),
            )

        output_prefix = Path(file.filename).stem if file.filename else "upload"
        response = pipeline.process_image(img, debug=debug, output_prefix=output_prefix)
        return response

    except Exception as e:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ProcessResponse(
                success=False,
                document_detected=False,
                processing_time_ms=0.0,
                error=ErrorDetail(
                    code="INTERNAL_SERVER_ERROR",
                    message=f"Pipeline exception: {str(e)}",
                ),
            ).model_dump(),
        )
