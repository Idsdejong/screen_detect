#!/usr/bin/env python3
"""
Export an RF-DETR checkpoint to ONNX and then build a TRT FP16 engine.

RF-DETR backbone uses 14×14 ViT patches — input size must be divisible by 14.
Recommended: 560×560 (14×40). Do NOT use 640 (not divisible by 14).

NOTE: rfdetr.export.tensorrt is still a draft PR as of 2026-04.
      We export to ONNX via model.export(), then call trtexec manually.

Output tensor names (confirmed from rfdetr source):
  "dets"    [1, 300, 4]   float32  — normalized cxcywh [0,1]
  "labels"  [1, 300, nc]  float32  — raw class logits (softmax in C++ postprocessor)

Usage:
  python export_rfdetr.py --weights runs/rfdetr/checkpoint_best_total.pth
                          --size 560 --profile profiles/mygame
                          --trtexec "C:/TensorRT-10.16.0.72/bin/trtexec.exe"
"""
import argparse
import json
import pathlib
import shutil
import subprocess


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--weights",  required=True,
                   help="Path to RF-DETR checkpoint (.pth or .ckpt)")
    p.add_argument("--size",     type=int, default=560,
                   help="Input size (must be divisible by 14). 560 recommended.")
    p.add_argument("--profile",  required=True, help="Path to profiles/<name>")
    p.add_argument("--variant",  default="base", choices=["small", "base", "large"])
    p.add_argument("--trtexec",  default="trtexec")
    p.add_argument("--fp16",     action="store_true", default=True)
    p.add_argument("--no-fp16",  dest="fp16", action="store_false")
    return p.parse_args()


def main():
    args = parse()
    import onnx

    assert args.size % 14 == 0, (
        f"Input size {args.size} is not divisible by 14 (RF-DETR ViT patch size). "
        f"Use 560 (14×40) instead."
    )

    out_dir = pathlib.Path(args.profile) / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    if args.variant == "small":
        from rfdetr import RFDETRSmall as RFDETR
    elif args.variant == "large":
        from rfdetr import RFDETRLarge as RFDETR
    else:
        from rfdetr import RFDETRBase as RFDETR

    print(f"[export_rfdetr] Loading checkpoint: {args.weights}")
    model = RFDETR(pretrain_weights=args.weights)

    # Export ONNX to a temp dir alongside the model weights
    tmp_dir = pathlib.Path(args.weights).parent / "onnx_export"
    tmp_dir.mkdir(exist_ok=True)

    print(f"[export_rfdetr] Exporting ONNX  size={args.size}×{args.size}")
    model.export(output_dir=str(tmp_dir), shape=(args.size, args.size))

    onnx_src = tmp_dir / "inference_model.onnx"
    if not onnx_src.exists():
        candidates = list(tmp_dir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"ONNX file not found in {tmp_dir}")
        onnx_src = candidates[0]

    # Verify tensor names and shapes
    print("[export_rfdetr] Verifying ONNX output tensors...")
    m = onnx.load(str(onnx_src))
    output_names = [o.name for o in m.graph.output]
    print(f"  ONNX outputs: {output_names}")

    for o in m.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"  {o.name}: {dims}")

    if "dets" not in output_names or "labels" not in output_names:
        print(f"[WARN] Expected 'dets' and 'labels' tensors. Got: {output_names}")
        print("  The C++ postprocessor (RfDetrPostprocessor) looks for these names.")
        print("  Check rfdetr version or open an issue at roboflow/rf-detr.")

    dst_onnx = out_dir / f"rfdetr_{args.variant}_{args.size}.onnx"
    shutil.copy(onnx_src, dst_onnx)
    print(f"  Saved ONNX: {dst_onnx}")

    # Build TRT engine
    engine_path = dst_onnx.with_suffix(".engine")
    cmd = [
        args.trtexec,
        f"--onnx={dst_onnx}",
        f"--saveEngine={engine_path}",
        "--noTF32",
        "--memPoolSize=workspace:2048MiB",
    ]
    if args.fp16:
        cmd.append("--fp16")

    print(f"[export_rfdetr] Building TRT engine...")
    subprocess.run(cmd, check=True)
    print(f"  Engine: {engine_path}")

    # Update profile.json rfdetr entry
    profile_path = pathlib.Path(args.profile) / "profile.json"
    if profile_path.exists():
        try:
            with open(profile_path) as f:
                cfg = json.load(f)
            rel_onnx = f"models/rfdetr_{args.variant}_{args.size}.onnx"
            if "models" in cfg and "rfdetr" in cfg["models"]:
                cfg["models"]["rfdetr"]["onnx_path"] = rel_onnx
                cfg["models"]["rfdetr"]["input_size"] = [args.size, args.size]
                with open(profile_path, "w") as f:
                    json.dump(cfg, f, indent=4)
                print(f"  Updated profile.json: rfdetr.onnx_path = {rel_onnx}")
        except Exception as e:
            print(f"[WARN] Could not update profile.json: {e}")

    print(f"\nDone. To use RF-DETR, set active_model='rfdetr' in profile.json or select it in the GUI.")


if __name__ == "__main__":
    main()
