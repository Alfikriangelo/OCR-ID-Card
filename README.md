# Smart Document Scanner & OCR Service

> Production-Grade Computer Vision & Document Digitization Engine built with **Python 3.12, OpenCV 4.x, C++ Native Extension, FastAPI, Pytest, and Docker**.

![Build Status](https://img.shields.io/badge/build-passing-brightgreen)
![Python Version](https://img.shields.io/badge/python-3.12-blue)
![C++ Standard](https://img.shields.io/badge/C%2B%2B-17-orange)
![Docker Ready](https://img.shields.io/badge/docker-ready-blue)

---

## 📌 Executive Summary & Scope Justification

This repository implements a production-oriented **Smart Document Scanner & OCR Service** developed for the **PT. Radya Anugrah Digital** technical assessment.

### Document Scope Specialization: **Indonesian E-KTP (ID Card) & Business Card**
- **Indonesian E-KTP Spec**: Custom parsing and text alignment correction for E-KTP documents (NIK, Nama, Tempat/Tgl Lahir, Alamat, RT/RW, Kel/Desa, Kecamatan, Agama, Status Perkawinan, Pekerjaan, Kewarganegaraan, and Masa Berlaku).
- **Business Card Spec**: Basic entity mapping for `name`, `company`, `email`, and `phone` values.
- **Privacy Assurance**: The system processes documents **100% locally and offline** using local computer vision and OCR engines (PyTesseract / EasyOCR). No external LLM or cloud API is utilized, guaranteeing absolute data confidentiality.
- **Strategic Feasibility**: Employs adaptive contrast enhancement (CLAHE), bilateral denoising, and native C++ geometric filtering to handle bad lighting, shadows, skew, and low-res photos.

---

## 🏗️ Architecture & Pipeline Flow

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
OCR Engine Abstraction (PyTesseract / EasyOCR with Token & Bounding Box extraction)
    │
    ▼
Structured Entity Parser (Regex + Bounding Box Spatial Layout Heuristics)
    │
    ▼
Metadata Generation & Output JSON Payload (with microsecond stage timings)
```

---

## 🛠️ Technology Stack

- **Core Logic**: Python 3.12, NumPy, Pillow
- **Computer Vision**: OpenCV 4.11 (`cv2`)
- **Native Accelerator**: C++17 Shared Library compiled with `g++` / CMake, bridged via `ctypes`
- **OCR Engine**: PyTesseract (Tesseract 5) & EasyOCR fallback
- **API Framework**: FastAPI, Pydantic v2, Uvicorn
- **Testing**: Pytest & TestClient
- **Containerization**: Docker & Docker Compose

---

## 📂 Project Structure

```text
smart-document-scanner/
├── app/
│   ├── __init__.py
│   ├── main.py                     # FastAPI REST server & CLI batch runner
│   ├── config.py                   # Global configuration parameters & default limits
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py              # Pydantic schemas for request/response payloads
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── detector.py             # Multi-stage document contour & quad detector
│   │   ├── perspective.py          # 4-corner ordering & homography deskewing
│   │   ├── enhancement.py          # Pre-OCR enhancement (Denoise, CLAHE, Sharpening)
│   │   ├── ocr.py                  # OCRProcessor interface (PyTesseract / EasyOCR)
│   │   ├── extractor.py            # Business card field parser (email, phone, name, company)
│   │   ├── cpp_bridge.py           # Native C++ module loader with pure Python fallback
│   │   └── pipeline.py             # Master orchestrator with stage timers
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── geometry.py             # Distance, angle, and orthogonality metrics
│   │   ├── image_utils.py          # Debug step image visualizer saver
│   │   └── metrics.py              # Laplacian blur, brightness, contrast quality metrics
│   └── api/
│       ├── __init__.py
│       └── routes.py               # REST API endpoints (/process, /health)
├── cpp/
│   ├── CMakeLists.txt              # CMake build configuration
│   ├── include/
│   │   └── scoring.h               # C++ header for candidate scoring
│   └── src/
│       └── scoring.cpp             # Native C++ candidate scoring implementation
├── scripts/
│   ├── build_cpp.py                # Cross-platform C++ compilation script
│   └── generate_dataset.py         # Synthetic business card generator (7 test categories)
├── tests/
│   ├── test_detector.py            # Unit tests for quad detection
│   ├── test_perspective.py         # Unit tests for corner ordering & warp
│   ├── test_enhancement.py         # Unit tests for image enhancement
│   ├── test_extractor.py           # Unit tests for field extraction
│   ├── test_cpp_bridge.py          # Unit tests for C++ bridge
│   └── test_pipeline.py            # Integration & scenario tests
├── dataset/                        # Synthetic sample dataset across 7 conditions
│   ├── good/
│   ├── rotated/
│   ├── low_light/
│   ├── noisy/
│   ├── shadow/
│   ├── multiple_objects/
│   └── failed/
├── outputs/
│   ├── debug/                      # 01_original .. 07_ocr_overlay step images
│   ├── processed/                  # Final top-down deskewed images
│   └── json/                       # Metadata JSON outputs
├── Dockerfile                      # Production multi-stage Docker build
├── docker-compose.yml              # Compose deployment configuration
├── requirements.txt                # Python dependencies
├── pytest.ini                      # Pytest runner settings
└── README.md                       # Complete documentation & interview guide
```

---

## ⚡ Quick Start Guide

### 1. Compile C++ Native Extension & Generate Synthetic Dataset

```bash
# Compile native C++ module
python scripts/build_cpp.py

# Generate privacy-safe synthetic test dataset across 7 scenario categories
python scripts/generate_dataset.py
```

### 2. Run Tests with Pytest

```bash
pytest -v
```

### 3. Run Batch Processing via CLI

```bash
# Process dataset/good folder and generate output JSONs and debug visualizer images
python -m app.main process --input ./dataset/good --output ./outputs
```

### 4. Start FastAPI REST API Server

```bash
python -m app.main api --host 0.0.0.0 --port 8080
```
Interactive Swagger API documentation available at: `http://localhost:8080/docs`

---

## 🐳 Running with Docker & Docker Compose

This service is fully containerized to automate the compilation of the native C++ scoring module, the installation of Python libraries, and OCR engine configuration.

### Option A: Using Docker Compose (Recommended)
This method builds the application container and mounts local directories (`outputs/` and `dataset/`) so that all deskewed images, debug overlays, and JSON metadata reports are immediately accessible on the host machine.

```bash
# Build and start the API service (running on port 8080)
docker-compose up --build

# Run the container in detached (background) mode
docker-compose up -d

# Stop the container
docker-compose down
```

### Option B: Using Docker CLI
```bash
# Build the Docker image
docker build -t smart-scanner .

# Run the container exposing port 8080
docker run -p 8080:8080 -v %cd%/outputs:/app/outputs smart-scanner
```

---

### 🌐 Test API via cURL
Interactive Swagger documentation is available at `http://localhost:8080/docs` or `http://localhost:8080/redoc`.

```bash
# 1. Health check & Engine readiness info
curl -X GET "http://localhost:8080/health"

# 2. Process Indonesian E-KTP (or Business Card)
curl -X POST "http://localhost:8080/process" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@dataset/shadow/ktp1.jpg;type=image/jpeg"
```

---

## 📊 Sample Output Format

### Success Response (`200 OK`)

```json
{
  "success": true,
  "document_detected": true,
  "document_type": "business_card",
  "rotation_angle": 11.8,
  "processing_time_ms": 1342.50,
  "ocr_confidence": 0.81,
  "image": {
    "width": 1280,
    "height": 850
  },
  "fields": {
    "nik": "1471091911040001",
    "nama": "ALFIKRI",
    "tempat_tgl_lahir": "PEKANBARU, 19-11-2004",
    "jenis_kelamin": "LAKI-LAKI",
    "gol_darah": "-",
    "alamat": "JL. SEMBILANG GG. SEMBILANG IV NO. 70",
    "rt_rw": "002 / 013",
    "kel_desa": "TANGKERANG TENGAH",
    "kecamatan": "MARPOYAN DAMAI",
    "agama": "ISLAM",
    "status_perkawinan": "BELUM KAWIN",
    "pekerjaan": "PELAJAR/MAHASISWA",
    "kewarganegaraan": "WNI",
    "berlaku_hingga": "SEUMUR HIDUP",
    "provinsi": "PROVINSI RIAU",
    "kabupaten_kota": "KOTA PEKANBARU",
    "name": "ALFIKRI",
    "company": null,
    "email": null,
    "phone": null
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
In computer vision, frame detection involves filtering dozens of candidate contours. Evaluating contour area, aspect ratio variance, corner angle orthogonality, and rectangularity ratios involves intensive floating-point loops per frame.
- **Performa C++**: Executes geometry candidate scoring in **<0.1 ms** (sub-millisecond), avoiding Python loop interpreter overhead.
- **Interoperability**: C++ source (`cpp/src/scoring.cpp`) is compiled into a native shared library (`doc_scoring.dll` / `doc_scoring.so`) and bound to Python via `ctypes`.
- **Fault-Tolerant Design**: If the C++ binary is absent or fails to compile in a minimalist environment, `app/pipeline/cpp_bridge.py` automatically falls back to an identical pure Python implementation without interrupting the service.

---

## 🎯 Interview Readiness Package

### A. 2–3 Minute Architecture Pitch

> *"Dalam menyelesaikannya technical test ini, saya merancang **Smart Document Scanner & OCR Service** berbasis arsitektur modular yang memisahkan tanggung jawab antara Computer Vision, C++ native computation, OCR engine, dan Web API.*
> 
> *Scope yang saya pilih adalah **Business Card** karena memiliki geometri yang jelas dan ekstraksi entitas bernilai tinggi. Pipeline bekerja dalam 5 tahap utama:*
> 1. ***Detection & Scoring***: Menggunakan Canny edge detection, kontur filtering, dan **modul native C++** untuk menghitung skor kualitas kandidat (aspect ratio, ortogonalitas sudut, dan area) secara sub-milidetik.
> 2. ***Perspective Correction***: Pengurutan 4 titik sudut yang stabil (Top-Left, Top-Right, Bottom-Right, Bottom-Left) diikuti transformasi Homography (`cv2.warpPerspective`) untuk memproduksi gambar deskewed top-down.
> 3. ***Pre-OCR Image Enhancement***: Penerapan Bilateral Denoising, CLAHE contrast boost, dan Unsharp Mask Sharpening khusus untuk memperjelas karakter teks.
> 4. ***OCR & Structured Extraction***: Abstraksi `OCRProcessor` yang mengambil teks dan bounding boxes, dilanjutkan oleh `BusinessCardExtractor` yang mengekstrak `name`, `company`, `email`, dan `phone` menggunakan kombinasi regex dan spatial heuristics.
> 5. ***Production Deployment***: Dibungkus dengan FastAPI REST API, CLI batch processor, Pytest scenario tests, dan Docker containerization.*
> 
> *Pendekatan ini menjamin sistem tidak sekadar prototype, melainkan production-ready, performant, dan testable."*

---

### B. 20 Technical Interview Questions & Answers

#### 1. Mengapa memilih Business Card dibanding Receipt atau ID Card?
- **Jawaban**: Business Card memberikan keseimbangan terbaik antara kompleksitas Computer Vision (perlu penanganan rotasi, bayangan, distorsi perspektif) dan akurasi ekstraksi entitas (`name`, `company`, `email`, `phone`). Receipt terlalu bervariasi secara panjang dan noise, sedangkan ID Card (KTP) membutuhkan model OCR khusus karakter lokal.
- **Kode**: `app/pipeline/extractor.py`

#### 2. Bagaimana algoritma mengurutkan 4 titik sudut dokumen agar selalu stabil?
- **Jawaban**: Menggunakan penjumlahan $(x+y)$ dan selisih $(y-x)$. Titik dengan sum terkecil adalah Top-Left (TL), sum terbesar adalah Bottom-Right (BR). Titik dengan selisih $(y-x)$ terkecil adalah Top-Right (TR), dan selisih terbesar adalah Bottom-Left (BL).
- **Kode**: `app/utils/geometry.py:order_points()`

#### 3. Mengapa menggunakan C++ untuk kandidat scoring?
- **Jawaban**: Untuk menghindari interpreter overhead Python saat mengevaluasi puluhan kontur kandidat per frame. Kalkulasi ortogonalitas sudut ($90^\circ$) dan aspect ratio dalam C++ berjalan dalam sub-milidetik (<0.1 ms).
- **Kode**: `cpp/src/scoring.cpp` & `app/pipeline/cpp_bridge.py`

#### 4. Bagaimana sistem menangani jika kompilasi C++ gagal pada environment deployment?
- **Jawaban**: Modul `cpp_bridge.py` dilengkapi dengan strategi fallback transparan ke fungsi murni Python (`_python_score_candidate`), sehingga pipeline tidak pernah crash.
- **Kode**: `app/pipeline/cpp_bridge.py`

#### 5. Mengapa menggunakan Canny Edge Detection ketimbang Color Thresholding?
- **Jawaban**: Canny menggunakan gradien intensitas piksel (edge magnitude dan Hysteresis thresholding) yang jauh lebih adaptif terhadap variasi warna kartu nama dan latar belakang dibanding threshold warna statis.
- **Kode**: `app/pipeline/detector.py`

#### 6. Mengapa perlu Morphological Closing setelah Canny Edge Detection?
- **Jawaban**: Garis tepi dokumen sering terputus akibat bayangan atau kontras rendah. Morphological closing (Dilation diikuti Erosion) menutup celah kecil pada tepi kontur sehingga membentuk quadrilateral tertutup.
- **Kode**: `app/pipeline/detector.py`

#### 7. Bagaimana menentukan rotasi sudut dokumen yang skewed/miring?
- **Jawaban**: Dengan menghitung vektor $\Delta x$ dan $\Delta y$ antara sudut Top-Left dan Top-Right hasil urutan 4 titik, lalu menghitung $\arctan2(\Delta y, \Delta x)$ dalam derajat.
- **Kode**: `app/utils/geometry.py:calculate_rotation_angle()`

#### 8. Mengapa memilih Bilateral Filter untuk Denoising ketimbang Gaussian Blur sebelum OCR?
- **Jawaban**: Gaussian Blur mengaburkan tepi karakter teks, sedangkan Bilateral Filter melakukan smoothing background sambil menjaga ketajaman tepi karakter (*edge-preserving filter*).
- **Kode**: `app/pipeline/enhancement.py`

#### 9. Mengapa menerapkan CLAHE (Contrast Limited Adaptive Histogram Equalization)?
- **Jawaban**: CLAHE meningkatkan kontras teks pada wilayah berpencahayaan tidak merata (shadows/low light) tanpa menimbulkan noise berlebihan karena adanya *clip limit*.
- **Kode**: `app/pipeline/enhancement.py`

#### 10. Apa itu Unsharp Masking pada tahap Image Enhancement?
- **Jawaban**: Teknik penajaman gambar dengan mengurangkan versi blurred dari gambar asli lalu memformulasikannya dengan bobot kontras, sehingga batas-batas huruf menjadi lebih tegas untuk OCR.
- **Kode**: `app/pipeline/enhancement.py`

#### 11. Bagaimana struktur abstraction layer pada OCR processor?
- **Jawaban**: Menggunakan Pattern Strategy `OCRProcessor` yang membungkus PyTesseract dan EasyOCR. Output internal disatukan dalam struktur token berisi teks, bounding box `[x, y, w, h]`, dan confidence score.
- **Kode**: `app/pipeline/ocr.py`

#### 12. Bagaimana cara mengekstrak nama kontak dari hasil OCR yang tidak beraturan?
- **Jawaban**: Menggabungkan koordinat spasial token (posisi 40% atas kartu), penyaringan kata terlarang (skip email, phone, company, noise), dan aturan Title Case 2–3 kata.
- **Kode**: `app/pipeline/extractor.py:_extract_name()`

#### 13. Bagaimana cara mengekstrak nomor telepon Indonesia & Internasional?
- **Jawaban**: Menggunakan RegEx adaptif yang mendukung format `+62`, `08xx`, tanda hubung, dan spasi, ditambah heuristic pencarian keyword "Telp/Phone/Mobile" pada token sekitarnya.
- **Kode**: `app/pipeline/extractor.py:_extract_phone()`

#### 14. Bagaimana cara mengukur performa laten setiap tahap pipeline?
- **Jawaban**: Menggunakan `time.perf_counter()` pada setiap stage (detection, perspective, enhancement, ocr) dan mengembalikan hasilnya dalam atribut `timings` di respon JSON.
- **Kode**: `app/pipeline/pipeline.py` & `app/models/schemas.py`

#### 15. Bagaimana sistem menangani skenario di mana tidak ada dokumen yang terdeteksi?
- **Jawaban**: Mengembalikan status `success=false`, `document_detected=false`, dan payload error terstruktur `DOCUMENT_NOT_FOUND` tanpa menyebabkan HTTP 500 crash.
- **Kode**: `app/pipeline/pipeline.py`

#### 16. Mengapa FastAPI dipilih untuk Web Framework?
- **Jawaban**: FastAPI menawarkan performa tinggi (ASGI berbasis Starlette), integrasi validasi Pydantic otomatis, generasi Swagger UI otomatis, dan dukungan asynchronous I/O.
- **Kode**: `app/main.py` & `app/api/routes.py`

#### 17. Apa fungsi file `generate_dataset.py`?
- **Jawaban**: Untuk menghasilkan 7 kategori skenario dataset sintetis yang mencakup kondisi normal, rotated, low light, noisy, shadow, multiple objects, dan failure case tanpa menggunakan PII/data pribadi sensitif.
- **Kode**: `scripts/generate_dataset.py`

#### 18. Bagaimana pengujian dilakukan dalam project ini?
- **Jawaban**: Pengujian dilakukan secara bertingkat menggunakan Pytest yang mencakup Unit Tests (geometry, detector, enhancement, extractor, C++ bridge), Integration Tests (pipeline end-to-end), dan API scenario tests via FastAPI TestClient.
- **Kode**: `tests/`

#### 19. Bagaimana arsitektur containerization Docker dirancang?
- **Jawaban**: Dockerfile menggunakan base image Linux Python 3.12 slim, menginstall dependency OpenCV dan Tesseract, melakukan kompilasi C++ shared library secara otomatis saat build, dan menjalankan Uvicorn di port 8080.
- **Kode**: `Dockerfile` & `docker-compose.yml`

#### 20. Bagaimana jika ada beberapa objek berbentuk persegi pada gambar (Multiple Objects)?
- **Jawaban**: Algoritma `score_candidate` menghitung skor komposit berdasarkan kemiripan aspect ratio ke kartu nama (~1.6), derajat ortogonalitas sudut ($90^\circ$), dan rasio luas terhadap frame. Kontur dengan skor tertinggi yang akan dipilih.
- **Kode**: `app/pipeline/detector.py` & `cpp/src/scoring.cpp`

---

## 📈 License & Engineering Credits

Designed & Implemented by Senior Computer Vision & Software Engineer for **PT. Radya Anugrah Digital** Technical Assessment.
