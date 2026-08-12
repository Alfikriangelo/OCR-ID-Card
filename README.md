# Layanan OCR & Pemindai Dokumen Pintar

> Mesin Pemindaian Dokumen & Digitalisasi tingkat Produksi yang dibangun dengan **Python 3.12, OpenCV 4.x, C++ Native Extension, FastAPI, Pytest, dan Docker**.

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Python Version](https://img.shields.io/badge/python-3.12-blue)
![C++ Standard](https://img.shields.io/badge/C%2B%2B-17-orange)
![Docker Ready](https://img.shields.io/badge/docker-ready-blue)

---

## 📌 Ringkasan Eksekutif & Cakupan Proyek

Repositori ini mengimplementasikan **Layanan OCR & Pemindai Dokumen Pintar** yang berorientasi produksi untuk pemrosesan E-KTP.

### Spesialisasi Cakupan Dokumen: **E-KTP Indonesia (Kartu Tanda Penduduk)**
- **Spesifikasi E-KTP Indonesia**: Custom parsing dan text alignment correction untuk dokumen E-KTP (NIK, Nama, Tempat/Tgl Lahir, Alamat, RT/RW, Kel/Desa, Kecamatan, Agama, Status Perkawinan, Pekerjaan, Kewarganegaraan, dan Masa Berlaku).
- **Jaminan Privasi**: Sistem memproses dokumen **100% secara lokal dan offline** menggunakan computer vision dan OCR engine lokal (PyTesseract / EasyOCR). Tidak ada LLM eksternal atau API cloud yang digunakan, menjamin kerahasiaan data mutlak.
- **Kelayakan Strategis**: Menggunakan adaptive contrast enhancement (CLAHE), bilateral denoising, dan C++ native geometric filtering untuk menangani pencahayaan buruk, bayangan, kemiringan (skew), dan foto resolusi rendah.

---

## 🏗️ Arsitektur & Alur Pipeline

```text
Input Image
    │
    ▼
Input Validation & Image Loading
    │
    ▼
Document Detection (Grayscale → Gaussian Blur → Adaptive Canny → Morphological Close)
    │
    ▼
Contour Filtering & Polygon Approximation (approxPolyDP)
    │
    ▼
Native C++ Candidate Scoring Engine (Aspect Ratio, Orthogonality, Rectangularity, Area)
    │
    ▼
Corner Ordering (Top-Left, Top-Right, Bottom-Right, Bottom-Left)
    │
    ▼
Perspective Correction (4-Point Homography Transformation Matrix & Warp)
    │
    ▼
Image Enhancement (Bilateral Denoise → CLAHE Contrast → Unsharp Mask Sharpening)
    │
    ▼
OCR Engine Abstraction (PyTesseract / EasyOCR dengan ekstraksi Token & Bounding Box)
    │
    ▼
Structured Entity Parser (Regex + Bounding Box Spatial Layout Heuristics)
    │
    ▼
Metadata Generation & Output JSON Payload (dengan pencatatan waktu mikrodetik)
```

---

## 🛠️ Technology Stack

- **Core Logic**: Python 3.12, NumPy, Pillow
- **Computer Vision**: OpenCV 4.11 (`cv2`)
- **Native Accelerator**: C++17 Shared Library dikompilasi dengan `g++` / CMake, dihubungkan via `ctypes`
- **OCR Engine**: PyTesseract (Tesseract 5) & EasyOCR fallback
- **API Framework**: FastAPI, Pydantic v2, Uvicorn
- **Testing**: Pytest & TestClient
- **Containerization**: Docker & Docker Compose

---

## 📂 Struktur Proyek

```text
smart-document-scanner/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI REST server & CLI batch runner
│   ├── config.py                   # Global configuration parameters & default limits
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py              # Pydantic schemas untuk request/response payload
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── detector.py             # Multi-stage document contour & quad detector
│   │   ├── perspective.py          # 4-corner ordering & homography deskewing
│   │   ├── enhancement.py          # Pre-OCR enhancement (Denoise, CLAHE, Sharpening)
│   │   ├── ocr.py                  # Antarmuka OCRProcessor (PyTesseract / EasyOCR)
│   │   ├── extractor.py            # E-KTP structured entity parser
│   │   ├── cpp_bridge.py           # Native C++ module loader dengan fallback Python murni
│   │   └── pipeline.py             # Master orchestrator dengan stage timers
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── geometry.py             # Distance, angle, dan orthogonality metrics
│   │   ├── image_utils.py          # Debug step image visualizer saver
│   │   └── metrics.py              # Metrik kualitas Laplacian blur, kecerahan, kontras
│   └── api/
│       ├── __init__.py
│       └── routes.py               # REST API endpoint (/process, /health)
├── cpp/
│   ├── CMakeLists.txt              # CMake build configuration
│   ├── include/
│   │   └── scoring.h               # Header C++ untuk candidate scoring
│   └── src/
│       └── scoring.cpp             # Implementasi candidate scoring C++ native
├── scripts/
│   ├── build_cpp.py                # Script kompilasi C++ lintas-platform
│   └── generate_dataset.py         # Generator dataset sintetis E-KTP (7 kategori pengujian)
├── tests/
│   ├── test_detector.py            # Unit tests untuk quad detection
│   ├── test_perspective.py         # Unit tests untuk corner ordering & warp
│   ├── test_enhancement.py         # Unit tests untuk image enhancement
│   ├── test_extractor.py           # Unit tests untuk field extraction
│   ├── test_cpp_bridge.py          # Unit tests untuk bridge C++
│   └── test_pipeline.py            # Integration & scenario tests
├── dataset/                        # Dataset sampel sintetis di 7 kondisi
│   │                               # Untuk melakukan testing, masukkan file gambar di folder ini.
│   ├── good/
│   ├── rotated/
│   ├── low_light/
│   ├── noisy/
│   ├── shadow/
│   ├── multiple_objects/
│   └── failed/                     # Khusus untuk skema gagal (dokumen gagal diproses)
├── outputs/
│   ├── debug/                      # Gambar langkah debug 01_original .. 07_ocr_overlay
│   ├── processed/                  # Hasil akhir gambar deskewed top-down
│   └── json/                       # Output metadata JSON
├── Dockerfile                      # Docker build multi-stage untuk produksi
├── docker-compose.yml              # Konfigurasi deployment Docker Compose
├── requirements.txt                # Dependency Python
├── pytest.ini                      # Pengaturan runner Pytest
└── README.md                       # Dokumentasi lengkap
```

---

## ⚡ Panduan Memulai Cepat

### 1. Kompilasi Ekstensi Native C++ & Hasilkan Dataset Sintetis

```bash
# Kompilasi modul C++ native
python scripts/build_cpp.py

# Hasilkan dataset pengujian sintetis yang aman untuk privasi di 7 kategori skenario
python scripts/generate_dataset.py
```

### 2. Jalankan Pengujian dengan Pytest

```bash
pytest -v
```

### 3. Jalankan Pemrosesan Batch/Satuan via CLI

```bash
# Proses folder dataset/good dan hasilkan JSON output serta gambar visualisasi debug
python -m app.main process --input ./dataset/good --output ./outputs
```

```bash
# Proses folder dataset/good/{nama_file.jpg} dan hasilkan JSON output serta gambar visualisasi debug
python -m app.main process --input ./dataset/good/ktp1.jpg --output ./outputs
```

### 4. Jalankan Server API REST FastAPI

```bash
python -m app.main api --host 0.0.0.0 --port 8080
```
Dokumentasi API Swagger interaktif tersedia di: `http://localhost:8080/docs`

---

## 🐳 Menjalankan dengan Docker & Docker Compose

Layanan ini sepenuhnya dikontainerisasi untuk mengotomatiskan kompilasi modul penilaian C++ native, instalasi pustaka Python, dan konfigurasi mesin OCR.

### Opsi A: Menggunakan Docker Compose (Direkomendasikan)
Metode ini membangun kontainer aplikasi dan menghubungkan direktori lokal (`outputs/` dan `dataset/`) sehingga semua gambar deskewed, overlay debug, dan laporan metadata JSON dapat langsung diakses di mesin host.

```bash
# Bangun dan jalankan layanan API (berjalan pada port 8080)
docker-compose up --build

# Jalankan kontainer di latar belakang (detached mode)
docker-compose up -d

# Hentikan kontainer
docker-compose down
```

### Opsi B: Menggunakan CLI Docker
```bash
# Bangun image Docker
docker build -t smart-scanner .

# Jalankan kontainer dengan mengekspos port 8080
docker run -p 8080:8080 -v %cd%/outputs:/app/outputs smart-scanner
```

---

### 🌐 Uji API via cURL
Dokumentasi Swagger interaktif tersedia di `http://localhost:8080/docs` atau `http://localhost:8080/redoc`.

```bash
# 1. Cek kesehatan & info kesiapan mesin
curl -X GET "http://localhost:8080/health"

# 2. Proses E-KTP Indonesia
curl -X POST "http://localhost:8080/process" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@dataset/shadow/ktp1.jpg;type=image/jpeg"
```

---

## 📊 Contoh Format Output

### Respon Sukses (`200 OK`)

```json
{
  "success": true,
  "document_detected": true,
  "document_type": "e-ktp",
  "rotation_angle": 11.8,
  "processing_time_ms": 1342.50,
  "ocr_confidence": 0.81,
  "image": {
    "width": 1280,
    "height": 850
  },
  "fields": {
    "nik": "1234567890123456",
    "nama": "BUDI SANTOSO",
    "tempat_tgl_lahir": "JAKARTA, 17-08-1995",
    "jenis_kelamin": "LAKI-LAKI",
    "gol_darah": "O",
    "alamat": "JL. MAWAR INDAH NO. 12",
    "rt_rw": "001 / 002",
    "kel_desa": "MELATI",
    "kecamatan": "CEMPAKA",
    "agama": "ISLAM",
    "status_perkawinan": "KAWIN",
    "pekerjaan": "KARYAWAN SWASTA",
    "kewarganegaraan": "WNI",
    "berlaku_hingga": "SEUMUR HIDUP",
    "provinsi": "PROVINSI DKI JAKARTA",
    "kabupaten_kota": "JAKARTA SELATAN"
  },
  "timings": {
    "detection_ms": 118.2,
    "perspective_ms": 32.4,
    "enhancement_ms": 112.1,
    "ocr_ms": 1058.8,
    "total_ms": 1342.5
  }
}
```

---

## ⚙️ C++ Native Integration Details

### Why C++ for Candidate Scoring?
Dalam computer vision, deteksi bingkai melibatkan penyaringan puluhan kontur kandidat. Mengevaluasi luas kontur, varians rasio aspek, ortogonalitas sudut-sudut, dan rasio rektangularitas melibatkan komputasi loop floating-point yang intensif per bingkai.
- **Performa C++**: Mengeksekusi penilaian kandidat geometri dalam waktu **<0,1 ms** (sub-milidetik), menghindari overhead interpreter loop Python.
- **Interoperabilitas**: Kode sumber C++ (`cpp/src/scoring.cpp`) dikompilasi menjadi library bersama native (`doc_scoring.dll` / `doc_scoring.so`) dan dihubungkan ke Python melalui `ctypes`.
- **Fault-Tolerant Design**: Jika file biner C++ tidak ada atau gagal dikompilasi di lingkungan minimal, `app/pipeline/cpp_bridge.py` secara otomatis dialihkan ke implementasi Python murni tanpa menghentikan layanan.

---

## 🎯 Pengujian & Dataset

Untuk melakukan pengujian pipeline OCR, Anda dapat menaruh file gambar dokumen pada folder di bawah `dataset/` sesuai dengan kategorinya.
Secara khusus, sub-folder `dataset/failed/` disiapkan untuk menguji ketahanan pipeline terhadap skema gagal (dokumen dengan distorsi ekstrim, blur parah, atau tidak mengandung dokumen sama sekali).

---

## 📈 Lisensi & Kredit Rekayasa

Dirancang & Diimplementasikan oleh Senior Computer Vision & Software Engineer.
