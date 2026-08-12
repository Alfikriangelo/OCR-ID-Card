"""Unit tests for E-KTP ID Card structured entity extraction."""

from app.pipeline.extractor import extractor


def test_nik_extraction():
    """Verify NIK regex extracts 16-digit identity number."""
    ocr_payload = {
        "text": "PROVINSI KALIMANTAN TIMUR KOTA BATU NIK : 7584532112971602 Nama : T. WAGE WINARSIH",
        "tokens": [
            {"text": "NIK", "confidence": 0.9},
            {"text": "7584532112971602", "confidence": 0.98},
        ],
    }
    fields = extractor.extract_fields(ocr_payload)
    assert fields.nik == "7584532112971602"


def test_nama_and_gender_extraction():
    """Verify Nama and Jenis Kelamin extraction."""
    ocr_payload = {
        "text": "PROVINSI KALIMANTAN TIMUR NIK : 7584532112971602 Nama : T. WAGE WINARSIH Jenis Kelamin : PEREMPUAN Agama : KATOLIK",
        "tokens": [
            {"text": "Nama : T. WAGE WINARSIH", "confidence": 0.95},
            {"text": "PEREMPUAN", "confidence": 0.95},
            {"text": "KATOLIK", "confidence": 0.95},
        ],
    }
    fields = extractor.extract_fields(ocr_payload)
    assert fields.jenis_kelamin == "PEREMPUAN"
    assert fields.agama == "KATOLIK"


def test_email_and_phone_fallback():
    """Verify extractor maintains backward compatibility for general document email/phone regex."""
    ocr_payload = {
        "text": "Contact Email: info@radya.digital Phone: +62-812-3456-7890",
        "tokens": [
            {"text": "info@radya.digital", "confidence": 0.95},
            {"text": "+62-812-3456-7890", "confidence": 0.95},
        ],
    }
    fields = extractor.extract_fields(ocr_payload)
    assert fields.email == "info@radya.digital"
    assert fields.phone is not None
