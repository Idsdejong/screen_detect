#!/usr/bin/env python3
import os
from pathlib import Path

_ROOT      = Path(__file__).resolve().parent.parent

DATA       = _ROOT / "data/game_0"
VARIANT    = "small"  # small  base  large
EPOCHS     = 50
BATCH      = 4       # RTX 3070 8 GB: 4 for base, 2 for large
GRAD_ACCUM = 4       # effective batch = BATCH * GRAD_ACCUM
LR         = 1e-4
OUTPUT_DIR = "runs/rfdetr"
RESOLUTION = 512     # must be divisible by 16 (patch size); small default
RESUME     = None    # path to .pth checkpoint to resume from, or None


def main():
    if VARIANT == "small":
        from rfdetr import RFDETRSmall as RFDETR
    elif VARIANT == "large":
        from rfdetr import RFDETRLarge as RFDETR
    else:
        from rfdetr import RFDETRBase as RFDETR

    print(f"[train_rfdetr] RF-DETR-{VARIANT.capitalize()}  resolution={RESOLUTION}  epochs={EPOCHS}  "
          f"batch={BATCH}  grad_accum={GRAD_ACCUM}  (effective={BATCH * GRAD_ACCUM})")
    print(f"  Dataset: {DATA}")

    model = RFDETR(resolution=RESOLUTION, pretrain_weights=RESUME)
    model.train(
        dataset_dir=str(DATA),
        epochs=EPOCHS,
        batch_size=BATCH,
        grad_accum_steps=GRAD_ACCUM,
        lr=LR,
        device="cuda",
        output_dir=OUTPUT_DIR,
    )
    print(f"\nDone. Best weights: {OUTPUT_DIR}/checkpoint_best_total.pth")


if __name__ == "__main__":
    main()
