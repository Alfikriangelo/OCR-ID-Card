"""Main application entrypoint providing FastAPI REST API server and CLI batch runner."""

import sys
import json
import argparse
from pathlib import Path
import uvicorn
from fastapi import FastAPI

from app.config import settings
from app.api.routes import router as api_router
from app.pipeline.pipeline import pipeline
from app.models.schemas import BatchProcessSummary

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Production-Grade Smart Document Scanner & OCR REST Service",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.include_router(api_router)

def run_cli_batch(input_path: str, output_dir: str = str(settings.OUTPUT_DIR), debug: bool = True) -> None:
    """CLI Batch Processing Engine for single files or input directories."""
    inp = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out_dir = settings.JSON_DIR
    json_out_dir.mkdir(parents=True, exist_ok=True)

    if not inp.exists():
        print(f"Error: Input path '{input_path}' does not exist.")
        sys.exit(1)

    image_files = []
    if inp.is_file():
        image_files.append(inp)
    else:
        # Recursive image search
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            image_files.extend(list(inp.glob(f"**/{ext}")))

    print(f"Starting batch scanning for {len(image_files)} image files...")
    
    results = {}
    success_count = 0
    total_time = 0.0

    for img_path in image_files:
        prefix = img_path.stem
        print(f"Processing: {img_path.name} ... ", end="")
        
        res = pipeline.process_image(img_path, debug=debug, output_prefix=prefix)
        results[img_path.name] = res
        total_time += res.processing_time_ms

        if res.success:
            success_count += 1
            print(f"SUCCESS ({res.processing_time_ms} ms)")
        else:
            err_msg = res.error.message if res.error else "Unknown error"
            print(f"FAILED ({err_msg})")

        # Save individual metadata JSON
        json_file = json_out_dir / f"{prefix}_metadata.json"
        with open(json_file, "w", encoding="utf-8") as f:
            f.write(res.model_dump_json(indent=2))

    avg_time = round(total_time / len(image_files), 2) if image_files else 0.0
    
    summary = BatchProcessSummary(
        total_images=len(image_files),
        successful_scans=success_count,
        failed_scans=len(image_files) - success_count,
        average_processing_time_ms=avg_time,
        results=results,
    )

    summary_file = out_dir / "batch_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write(summary.model_dump_json(indent=2))

    print("\n--- Batch Processing Completed ---")
    print(f"Total Images: {len(image_files)}")
    print(f"Successful Scans: {success_count}")
    print(f"Failed Scans: {len(image_files) - success_count}")
    print(f"Avg Processing Time: {avg_time} ms")
    print(f"Summary JSON saved to: {summary_file}")

def main():
    parser = argparse.ArgumentParser(description="Smart Document Scanner & OCR CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Command: api
    api_parser = subparsers.add_parser("api", help="Start FastAPI REST Server")
    api_parser.add_argument("--host", default="0.0.0.0", help="Host IP address")
    api_parser.add_argument("--port", type=int, default=8080, help="Port number")

    # Command: process
    proc_parser = subparsers.add_parser("process", help="Process single image or input directory")
    proc_parser.add_argument("--input", "-i", required=True, help="Path to image file or dataset folder")
    proc_parser.add_argument("--output", "-o", default=str(settings.OUTPUT_DIR), help="Output directory")
    proc_parser.add_argument("--no-debug", action="store_true", help="Disable debug visualizer image output")

    args = parser.parse_args()

    if args.command == "api":
        print(f"Starting FastAPI Server on {args.host}:{args.port}...")
        uvicorn.run("app.main:app", host=args.host, port=args.port, reload=True)
    elif args.command == "process":
        run_cli_batch(args.input, args.output, debug=not args.no_debug)
    else:
        # Default behavior: run API server if no args passed
        uvicorn.run("app.main:app", host="0.0.0.0", port=8080)

if __name__ == "__main__":
    main()
