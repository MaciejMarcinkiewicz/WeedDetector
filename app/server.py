#!/usr/bin/env python3
"""FastAPI server for ONNX-based YOLO inference."""

from __future__ import annotations

import io
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
from ultralytics import YOLO
import numpy as np

MODEL_FILE = Path(__file__).resolve().parent / "best.onnx"


class BoundingBox(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    confidence: float
    class_id: int
    label: str | None = None


class PredictionResponse(BaseModel):
    model_path: str
    image_width: int
    image_height: int
    detections: List[BoundingBox]


class HealthResponse(BaseModel):
    status: str
    model_path: str


app = FastAPI(title="WeedDetector ONNX Server")
model: YOLO | None = None


def load_model(model_path: Path) -> YOLO:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return YOLO(str(model_path), task="detect")


@app.on_event("startup")
def startup_event() -> None:
    global model
    try:
        model = load_model(MODEL_FILE)
    except FileNotFoundError as exc:
        raise RuntimeError(str(exc)) from exc


def read_image(file: UploadFile) -> np.ndarray:
    contents = file.file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image") from exc

    return np.array(image)


def parse_detections(results: list) -> List[BoundingBox]:
    if not results:
        return []

    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = getattr(boxes, "xyxy", None)
    conf = getattr(boxes, "conf", None)
    cls = getattr(boxes, "cls", None)

    if xyxy is None or conf is None or cls is None:
        return []

    xyxy = xyxy.cpu().numpy().tolist()
    conf = conf.cpu().numpy().tolist()
    cls = cls.cpu().numpy().astype(int).tolist()

    names = getattr(model, "names", None) or {}
    detections: List[BoundingBox] = []

    for box, score, class_id in zip(xyxy, conf, cls):
        xmin, ymin, xmax, ymax = box
        detections.append(
            BoundingBox(
                xmin=float(xmin),
                ymin=float(ymin),
                xmax=float(xmax),
                ymax=float(ymax),
                confidence=float(score),
                class_id=int(class_id),
                label=str(names.get(class_id, "")) if names else None,
            )
        )

    return detections


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_path=str(MODEL_FILE))


@app.post("/predict", response_model=PredictionResponse)
def predict(image: UploadFile = File(...)) -> PredictionResponse:
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    image_array = read_image(image)
    height, width = image_array.shape[:2]

    try:
        results = model(image_array, imgsz=640, conf=0.1)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    detections = parse_detections(results)
    return PredictionResponse(
        model_path=str(MODEL_FILE),
        image_width=width,
        image_height=height,
        detections=detections,
    )


@app.exception_handler(HTTPException)
def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=False)
