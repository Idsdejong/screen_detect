#!/usr/bin/env python3
"""
Export RF-DETR checkpoint to ONNX and verify output tensors.

RF-DETR small uses patch_size=16 — input must be divisible by 16.
Output tensors:
  "dets"    [1, 300, 4]   float32  — normalized cxcywh [0,1]
  "labels"  [1, 300, nc]  float32  — raw class logits (softmax in C++ postprocessor)
"""
import json
import pathlib
import shutil

import onnx

_ROOT   = pathlib.Path(__file__).resolve().parent.parent

WEIGHTS = _ROOT / "runs/rfdetr/checkpoint_best_regular.pth"
SIZE    = 512         # must be divisible by 16 (small patch size); 512 = 32×16
VARIANT = "small"     # small  base  large
PROFILE = _ROOT / "profiles/example"


def main():
    assert SIZE % 16 == 0, f"SIZE {SIZE} must be divisible by 16 (patch size for small)"

    out_dir = PROFILE / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    if VARIANT == "small":
        from rfdetr import RFDETRSmall as RFDETR
    elif VARIANT == "large":
        from rfdetr import RFDETRLarge as RFDETR
    else:
        from rfdetr import RFDETRBase as RFDETR

    print(f"[export_rfdetr] Loading {WEIGHTS}")
    model = RFDETR(resolution=SIZE, pretrain_weights=str(WEIGHTS))

    tmp_dir = pathlib.Path(WEIGHTS).parent / "onnx_export"
    tmp_dir.mkdir(exist_ok=True)

    print(f"[export_rfdetr] Exporting ONNX  size={SIZE}×{SIZE}")
    model.export(output_dir=str(tmp_dir), shape=(SIZE, SIZE))

    onnx_src = tmp_dir / "inference_model.onnx"
    if not onnx_src.exists():
        candidates = list(tmp_dir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"ONNX not found in {tmp_dir}")
        onnx_src = candidates[0]

    print("[export_rfdetr] Verifying ONNX output tensors...")
    m = onnx.load(str(onnx_src))
    output_names = [o.name for o in m.graph.output]
    for o in m.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"  {o.name}: {dims}")

    if "dets" not in output_names or "labels" not in output_names:
        print(f"[WARN] Expected 'dets' and 'labels'. Got: {output_names}")
        print("  Check rfdetr version — C++ postprocessor looks for these names.")

    dst_onnx = out_dir / f"rfdetr_{VARIANT}_{SIZE}.onnx"
    shutil.copy(onnx_src, dst_onnx)

    profile_path = PROFILE / "profile.json"
    if profile_path.exists():
        with open(profile_path) as f:
            cfg = json.load(f)
        rel_onnx = f"models/rfdetr_{VARIANT}_{SIZE}.onnx"
        if "models" in cfg and "rfdetr" in cfg["models"]:
            cfg["models"]["rfdetr"]["onnx_path"] = rel_onnx
            cfg["models"]["rfdetr"]["input_size"] = [SIZE, SIZE]
            with open(profile_path, "w") as f:
                json.dump(cfg, f, indent=4)
            print(f"  Updated profile.json: rfdetr.onnx_path = {rel_onnx}")

    print(f"\nDone. Saved: {dst_onnx}")


if __name__ == "__main__":
    main()
