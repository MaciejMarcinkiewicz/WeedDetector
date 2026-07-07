#!/usr/bin/env python3
"""Quick YOLO inference with a specified weights file."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

DEFAULT_WEIGHTS = Path("runs/train/weedcropFreezed-2/weights/best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO inference with custom weights")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Path to the .pt weights file")
    parser.add_argument("--source", required=True, help="Image, video, directory, or webcam index")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--conf", type=float, default=0.10, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="IoU threshold")
    parser.add_argument("--device", default="0", help="CUDA device (e.g. 0, 1) or 'cpu'")
    parser.add_argument("--project", default="runs/detect", help="Output directory for detections")
    parser.add_argument("--name", default="exp", help="Name of the current inference run")
    parser.add_argument("--stream", action="store_true", help="Stream inference for video/webcam sources")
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

    source = args.source
    if source not in {"0", "1"} and not any(source.startswith(prefix) for prefix in ("http://", "https://", "rtsp://")):
        source = str(resolve_path(source))

    print(f"Running inference with weights: {weights_path}")
    print(f"Source: {source}")

    model = YOLO(str(weights_path))
    results = model(
        source=source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        project=str(resolve_path(args.project)),
        name=args.name,
        stream=args.stream,
        save=True,
    )

    print(f"Inference complete. Results saved in: {resolve_path(args.project) / args.name}")
    if not args.stream and results:
        result = results[0]
        print(f"Detected {len(result.boxes)} objects")


if __name__ == "__main__":
    main()
