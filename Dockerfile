# Production-grade Dockerfile for Smart Document Scanner & OCR Service

FROM python:3.12-slim AS base

# Prevent Python from writing bytecode and buffer stdout
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Install system dependencies (OpenCV requirements, Tesseract OCR engine, G++ compiler for C++ scoring module)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    cmake \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-ind \
    libtesseract-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy python dependencies file and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Compile native C++ candidate scoring shared library (.so)
RUN python scripts/build_cpp.py

# Ensure Tesseract environment binary path setting for Linux
ENV TESSERACT_CMD=/usr/bin/tesseract

# Expose REST API port
EXPOSE 8080

# Run FastAPI server via Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
