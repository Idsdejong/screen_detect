#!/usr/bin/env python3
import os
from pathlib import Path
from ultralytics import YOLO

_ROOT   = Path(__file__).resolve().parent.parent

# Fix: MLflow requires a proper URI scheme; Windows paths need file:/// prefix
os.environ.setdefault("MLFLOW_TRACKING_URI", (_ROOT / "runs/mlflow").as_uri())

DATA    = _ROOT / "data/game_0/data.yaml"
VARIANT = "n"        # n=nano  s=small  m=medium  l=large  x=xlarge
IMGSZ   = 640        # divisible by 32
EPOCHS  = 100
BATCH   = 16
DEVICE  = "0"        # GPU index or "cpu"
PROJECT = str(_ROOT / "runs/yolo26")
NAME    = "train"


def main():
    print(f"[train_yolo26] yolo26{VARIANT}.pt  imgsz={IMGSZ}  epochs={EPOCHS}  batch={BATCH}")
    model = YOLO(f"yolo26{VARIANT}.pt")
    model.train(
        data=str(DATA),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        project=PROJECT,
        name=NAME,
    )
    print(f"\nDone. Best weights: {PROJECT}/{NAME}/weights/best.pt")


if __name__ == "__main__":
    main()
