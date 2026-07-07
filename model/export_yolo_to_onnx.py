#!/usr/bin/env python3
"""Export a trained Ultralytics YOLO model to ONNX format."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

DEFAULT_WEIGHTS = Path("runs/train/weedcropFreezed-2/weights/best.pt")
DEFAULT_OUTPUT_DIR = Path("runs/onnx")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a YOLO model to ONNX format")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to the .pt weights file")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Directory to save the ONNX model")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size for the exported model")
    parser.add_argument("--device", default="cpu", help="Device to load the model on for export (cpu or gpu)")
    parser.add_argument("--simplify", action="store_true", help="Simplify the exported ONNX model")
    parser.add_argument("--dynamic", action="store_true", help="Export ONNX model with dynamic input shape")
    return parser.parse_args()


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path.resolve()


def main() -> None:
    args = parse_args()

    weights_path = resolve_path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    output_dir = resolve_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Exporting weights: {weights_path}")
    print(f"Output directory: {output_dir}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    print(f"Simplify: {args.simplify}")
    print(f"Dynamic input shape: {args.dynamic}")

    model = YOLO(str(weights_path))

    export_kwargs = {
        "imgsz": args.imgsz,
        "device": args.device,
        "simplify": args.simplify,
        "dynamic": args.dynamic,
        "project": str(output_dir),
        "name": weights_path.stem,
    }

    export_kwargs = {k: v for k, v in export_kwargs.items() if v is not None}

    exported_path = model.export(format="onnx", **export_kwargs)
    exported_path = Path(exported_path).resolve()

    if exported_path.exists():
        print(f"ONNX export complete: {exported_path}")
    else:
        print(f"ONNX export finished, but output file was not found: {exported_path}")


if __name__ == "__main__":
    main()
