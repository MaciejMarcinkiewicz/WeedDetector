from __future__ import annotations
import argparse
import os
from pathlib import Path
import mlflow
from ultralytics import YOLO
from ultralytics import settings
DEFAULT_DATASET = Path("/home/maciej/dev/WeedDetector/model/data/weedcrop-image-dataset/versions/1/WeedCrop.v1i.yolov5pytorch/data.yaml")


settings.update({"mlflow": True})

mlflow.set_tracking_uri("runs/mlflow") 
mlflow.set_experiment("YOLO weeds")

mlflow.config.enable_system_metrics_logging()
mlflow.config.set_system_metrics_sampling_interval(1)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO model with Ultralytics")
    parser.add_argument("--model", default="yolo26n.pt", help="YOLO weights/model to start from")
    parser.add_argument("--data", default=str(DEFAULT_DATASET), help="Path to the dataset YAML file")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--device", default="0", help="CUDA device (e.g. 0, 1) or 'cpu'")
    parser.add_argument("--workers", type=int, default=8, help="Number of data loader workers")
    parser.add_argument("--project", default="runs/train", help="Output directory for training runs")
    parser.add_argument("--name", default="weedcrop", help="Name of the current training run")
    parser.add_argument("--optimizer", default="auto", help="Optimizer to use (auto, SGD, Adam, AdamW)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()
def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path.resolve()
def main() -> None:
    args = parse_args()
    data_path = resolve_path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    project_dir = resolve_path(args.project)
    project_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training YOLO model {args.model} using dataset: {data_path}")
    model = YOLO(args.model)
    
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=args.device,
        workers=args.workers,
        project=str(project_dir),
        name=args.name,
        optimizer=args.optimizer,
        seed=args.seed,
        pretrained=True,
        plots=True,
        freeze=10,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        lr0=0.001
    )
    print(f"Training finished. Results saved in: {project_dir / args.name}")
if __name__ == "__main__":
    main()