"""Build script to compile C++ candidate scoring module into shared library."""

import os
import sys
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CPP_DIR = BASE_DIR / "cpp"
SRC_FILE = CPP_DIR / "src" / "scoring.cpp"
BUILD_DIR = CPP_DIR / "build"

def build_cpp_extension() -> Path:
    """Compile C++ code into shared library (.dll / .so)."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    
    if sys.platform == "win32":
        output_name = BUILD_DIR / "doc_scoring.dll"
        cmd = [
            "g++", "-shared", "-O3",
            "-I", str(CPP_DIR / "include"),
            str(SRC_FILE),
            "-o", str(output_name)
        ]
    else:
        output_name = BUILD_DIR / "doc_scoring.so"
        cmd = [
            "g++", "-shared", "-fPIC", "-O3",
            "-I", str(CPP_DIR / "include"),
            str(SRC_FILE),
            "-o", str(output_name)
        ]
    
    print(f"Building C++ Extension: {' '.join(cmd)}")
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"Successfully compiled C++ module: {output_name}")
        return output_name
    except Exception as e:
        print(f"Warning: C++ compilation failed: {e}")
        print("Python pipeline will fallback to pure Python scoring implementation.")
        return output_name

if __name__ == "__main__":
    build_cpp_extension()
