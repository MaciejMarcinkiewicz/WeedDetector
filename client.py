#!/usr/bin/env python3
"""Client for sending images to the WeedDetector FastAPI server and saving a labeled output image."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send an image to the WeedDetector API and save a labeled result.")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict", help="Prediction endpoint URL")
    parser.add_argument("--output", help="Path to save the labeled image")
    parser.add_argument("--threshold", type=float, default=0.0, help="Minimum confidence threshold for displayed detections")
    return parser.parse_args()


def load_image(image_path: Path) -> Image.Image:
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    return Image.open(image_path).convert("RGB")


def draw_detections(image: Image.Image, detections: list, threshold: float = 0.0) -> Image.Image:
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for det in detections:
        conf = det.get("confidence", 0.0)
        if conf < threshold:
            continue

        xmin = det.get("xmin", 0.0)
        ymin = det.get("ymin", 0.0)
        xmax = det.get("xmax", 0.0)
        ymax = det.get("ymax", 0.0)
        label = det.get("label") or f"class_{det.get('class_id', 0)}"
        text = f"{label} {conf:.2f}"

        draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=2)
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        text_bg = [xmin, max(ymin - text_height - 4, 0), xmin + text_width + 4, ymin]
        draw.rectangle(text_bg, fill="red")
        draw.text((xmin + 2, max(ymin - text_height - 2, 0)), text, fill="white", font=font)

    return image


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve() if args.output else None

    image = load_image(image_path)

    with open(image_path, "rb") as f:
        files = {"image": (image_path.name, f, "image/jpeg")}
        response = requests.post(args.url, files=files)

    response.raise_for_status()
    data = response.json()

    detections = data.get("detections", [])
    if not detections:
        print("No detections returned by the server.")
    else:
        print(f"Received {len(detections)} detections:")
        for det in detections:
            label = det.get("label") or f"class_{det.get('class_id')}"
            print(
                f"- {label}: {det.get('confidence', 0.0):.3f} "
                f"[{det.get('xmin'):.1f}, {det.get('ymin'):.1f}, {det.get('xmax'):.1f}, {det.get('ymax'):.1f}]"
            )

    labeled = draw_detections(image, detections, threshold=args.threshold)

    if output_path is None:
        output_path = image_path.parent / f"labeled_{image_path.name}"

    labeled.save(output_path)
    print(f"Saved labeled image to: {output_path}")


if __name__ == "__main__":
    main()
