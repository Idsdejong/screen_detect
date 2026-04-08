#!/usr/bin/env python3
"""
Fine-tune YOLO26 on a custom dataset in YOLO (Roboflow) format.

Dataset structure expected (Roboflow YOLOv8 export):
  dataset/
    images/train/   *.jpg
    images/val/     *.jpg
    labels/train/   *.txt  (class cx cy w h, normalized)
    labels/val/     *.txt
    data.yaml

Usage:
  python train_yolo26.py --data dataset/data.yaml --variant n --imgsz 320
"""
import argparse


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data",    required=True, help="Path to data.yaml")
    p.add_argument("--variant", default="n", choices=["n", "s", "m", "l", "x"],
                   help="Model size: n=nano, s=small, m=medium, l=large, x=xlarge")
    p.add_argument("--imgsz",   type=int, default=320,
                   help="Input resolution. Must be divisible by 32.")
    p.add_argument("--epochs",  type=int, default=100)
    p.add_argument("--batch",   type=int, default=16)
    p.add_argument("--device",  default="0", help="GPU index or 'cpu'")
    p.add_argument("--project", default="runs/yolo26")
    p.add_argument("--name",    default="train")
    return p.parse_args()


def main():
    args = parse()
    from ultralytics import YOLO

    print(f"[train_yolo26] Loading yolo26{args.variant}.pt (pretrained COCO)")
    model = YOLO(f"yolo26{args.variant}.pt")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )

    best = f"{args.project}/{args.name}/weights/best.pt"
    print(f"\nTraining complete. Best weights: {best}")
    print(f"Next step: python export_yolo26.py --weights {best} --imgsz {args.imgsz} --profile profiles/<name>")


if __name__ == "__main__":
    main()
