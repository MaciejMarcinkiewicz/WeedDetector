# WeedDetector

A YOLO-based weed detection project with ONNX export and a FastAPI server.

## Project structure

- `app/server.py` - FastAPI server for ONNX inference
- `app/best.onnx` - exported ONNX model used by the server
- `app/Dockerfile` - container image definition for the FastAPI service
- `model/train_yolo.py` - training script for YOLO with Ultralytics
- `model/infer_yolo.py` - inference script for YOLO weights
- `model/export_yolo_to_onnx.py` - export a trained YOLO model to ONNX

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

This includes the multipart dependency required by FastAPI for file uploads, plus `onnx` and `onnxruntime` for Ultralytics ONNX export and ONNX model inference.

If you prefer Conda, use your existing `yolo` environment and install requirements there:

```bash
conda activate yolo
pip install -r requirements.txt
```

## Export a model to ONNX

Use the export script to convert a trained `.pt` model into ONNX:

```bash
conda run -n yolo python model/export_yolo_to_onnx.py --weights runs/train/weedcropFreezed-2/weights/best.pt --output runs/onnx
```

If you want the FastAPI server to use the exported model, copy or move the output ONNX file to `app/best.onnx`.

```bash
cp runs/onnx/best.onnx app/best.onnx
```

## Run the FastAPI server

Start the server from the repository root:

```bash
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Then use the API endpoints:

- `GET /health` - verify the server and model are loaded
- `POST /predict` - upload an image file and receive detection results

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "image=@path/to/image.jpg"
```

## Docker

Build the Docker image from the repository root and point to the `app/Dockerfile`:

```bash
docker build -t weeddetector-app -f app/Dockerfile .
```

Run the container:

```bash
docker run --rm -p 8000:8000 weeddetector-app
```

## Notes

- `app/server.py` loads `app/best.onnx` by default.
- If you export a new ONNX model, replace `app/best.onnx` or update the path in `app/server.py`.
- The Docker image installs the Python requirements and exposes port `8000`.
