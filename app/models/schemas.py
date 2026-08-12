"""Pydantic schemas for API requests, responses, and pipeline metadata."""

from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


class ImageDimensions(BaseModel):
    """Image resolution details."""
    width: int = Field(..., description="Image width in pixels")
    height: int = Field(..., description="Image height in pixels")


class ExtractedFields(BaseModel):
    """Structured entity fields extracted from document (E-KTP / Business Card)."""
    # E-KTP Specific Fields
    nik: Optional[str] = Field(None, description="16-digit Nomor Induk Kependudukan (NIK)")
    nama: Optional[str] = Field(None, description="Nama Lengkap")
    tempat_tgl_lahir: Optional[str] = Field(None, description="Tempat dan Tanggal Lahir")
    jenis_kelamin: Optional[str] = Field(None, description="Jenis Kelamin (LAKI-LAKI / PEREMPUAN)")
    gol_darah: Optional[str] = Field(None, description="Golongan Darah")
    alamat: Optional[str] = Field(None, description="Alamat Jalan")
    rt_rw: Optional[str] = Field(None, description="RT / RW")
    kel_desa: Optional[str] = Field(None, description="Kelurahan / Desa")
    kecamatan: Optional[str] = Field(None, description="Kecamatan")
    agama: Optional[str] = Field(None, description="Agama")
    status_perkawinan: Optional[str] = Field(None, description="Status Perkawinan")
    pekerjaan: Optional[str] = Field(None, description="Pekerjaan")
    kewarganegaraan: Optional[str] = Field(None, description="Kewarganegaraan")
    berlaku_hingga: Optional[str] = Field(None, description="Masa Berlaku KTP")
    provinsi: Optional[str] = Field(None, description="Provinsi Header")
    kabupaten_kota: Optional[str] = Field(None, description="Kabupaten/Kota Header")

    # Business Card Fields (Backward Compatibility)
    name: Optional[str] = Field(None, description="Contact Name")
    company: Optional[str] = Field(None, description="Company Name")
    email: Optional[str] = Field(None, description="Email Address")
    phone: Optional[str] = Field(None, description="Phone Number")



class PipelineTimings(BaseModel):
    """Processing stage latency measurements in milliseconds."""
    detection_ms: float = Field(..., description="Document detection runtime in ms")
    perspective_ms: float = Field(..., description="Perspective correction runtime in ms")
    enhancement_ms: float = Field(..., description="Image enhancement runtime in ms")
    ocr_ms: float = Field(..., description="OCR text recognition runtime in ms")
    total_ms: float = Field(..., description="Total pipeline runtime in ms")


class ErrorDetail(BaseModel):
    """Structured error payload."""
    code: str = Field(..., description="Error classification code")
    message: str = Field(..., description="Human readable error description")


class ProcessResponse(BaseModel):
    """Standard output schema for single document processing."""
    success: bool = Field(..., description="Status flag indicating overall processing success")
    document_detected: bool = Field(..., description="Flag indicating if valid document quad was detected")
    document_type: str = Field("business_card", description="Document type classification")
    rotation_angle: float = Field(0.0, description="Detected skew/rotation angle in degrees")
    processing_time_ms: float = Field(..., description="Total runtime in milliseconds")
    ocr_confidence: float = Field(0.0, description="Average OCR confidence score between 0.0 and 1.0")
    image: Optional[ImageDimensions] = Field(None, description="Input image dimensions")
    fields: Optional[ExtractedFields] = Field(None, description="Structured field extraction results")
    timings: Optional[PipelineTimings] = Field(None, description="Detailed stage timings")
    error: Optional[ErrorDetail] = Field(None, description="Error detail if processing failed")


class BatchProcessSummary(BaseModel):
    """Summary metrics for batch folder processing."""
    total_images: int = Field(..., description="Total images in batch")
    successful_scans: int = Field(..., description="Successfully processed documents count")
    failed_scans: int = Field(..., description="Failed scans count")
    average_processing_time_ms: float = Field(..., description="Mean runtime per image in ms")
    results: Dict[str, ProcessResponse] = Field(..., description="Map of filename to process response")
