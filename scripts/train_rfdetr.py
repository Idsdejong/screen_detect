#!/usr/bin/env python3
"""
Fine-tune RF-DETR on a COCO-format dataset.

RF-DETR uses DETR-style bipartite matching — NMS-free.
Converges faster than YOLO (~50 epochs vs ~100).

Dataset layout expected by RF-DETR:
  dataset_coco/
    images/train/   *.jpg
    images/val/     *.jpg
    annotations/
      train.json    (COCO format)
      val.json

If your data is in Roboflow YOLO format, run convert_yolo_to_coco.py first,
or re-export from Roboflow choosing "COCO" format directly.

Usage:
  python train_rfdetr.py --data dataset_coco/ --variant base --epochs 50
"""
import argparse


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data",       required=True,
                   help="Path to COCO-format dataset root")
    p.add_argument("--variant",    default="base",
                   choices=["small", "base", "large"],
                   help="RF-DETR variant: small~48 mAP, base~53 mAP, large=best")
    p.add_argument("--epochs",     type=int, default=50,
                   help="DETR converges faster than YOLO; 50 is usually sufficient")
    p.add_argument("--batch",      type=int, default=4,
                   help="Per-GPU batch size. RTX 3070 8 GB: use 4 for base, 2 for large")
    p.add_argument("--grad_accum", type=int, default=4,
                   help="Gradient accumulation steps. Effective batch = batch * grad_accum")
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--output_dir", default="runs/rfdetr")
    p.add_argument("--resume",     default=None,
                   help="Path to checkpoint to resume from (.pth or .ckpt)")
    return p.parse_args()


def main():
    args = parse()

    if args.variant == "small":
        from rfdetr import RFDETRSmall as RFDETR
    elif args.variant == "large":
        from rfdetr import RFDETRLarge as RFDETR
    else:
        from rfdetr import RFDETRBase as RFDETR

    print(f"[train_rfdetr] RF-DETR-{args.variant.capitalize()}")
    print(f"  Dataset:   {args.data}")
    print(f"  Epochs:    {args.epochs}")
    print(f"  Batch:     {args.batch}  grad_accum={args.grad_accum}  "
          f"(effective batch={args.batch * args.grad_accum})")

    model = RFDETR(pretrain_weights=args.resume)
    model.train(
        dataset_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        device="cuda",
        output_dir=args.output_dir,
    )

    best = f"{args.output_dir}/checkpoint_best_total.pth"
    print(f"\nTraining complete. Best weights: {best}")
    print(f"Next step: python export_rfdetr.py --weights {best} --profile profiles/<name>")


if __name__ == "__main__":
    main()
