#!/usr/bin/env python3
"""
Export a trained YOLO26 .pt to NMS-free ONNX, verify output shape, then build TRT engine.

end2end=True removes the one-to-many training head, keeping only the one-to-one head.
Output shape: [1, 300, 6]  — [x1, y1, x2, y2, conf, class_id] in model pixel coords (xyxy).
No NMS step needed at inference.

Usage:
  python export_yolo26.py --weights runs/yolo26/train/weights/best.pt
                          --imgsz 320 --profile profiles/mygame
                          --trtexec "C:/TensorRT-10.16.0.72/bin/trtexec.exe"
"""
import argparse
import pathlib
import shutil
import subprocess


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--weights",  required=True, help="Path to .pt file")
    p.add_argument("--imgsz",    type=int, default=320)
    p.add_argument("--profile",  required=True, help="Path to profiles/<name>")
    p.add_argument("--trtexec",  default="trtexec",
                   help="Path to trtexec binary")
    p.add_argument("--fp16",     action="store_true", default=True)
    p.add_argument("--no-fp16",  dest="fp16", action="store_false")
    return p.parse_args()


def main():
    args = parse()
    from ultralytics import YOLO
    import onnx

    assert args.imgsz % 32 == 0, f"imgsz {args.imgsz} must be divisible by 32"

    out_dir = pathlib.Path(args.profile) / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Export NMS-free ONNX
    print(f"[export_yolo26] Exporting {args.weights}  imgsz={args.imgsz}  end2end=True")
    model = YOLO(args.weights)
    model.export(
        format="onnx",
        imgsz=args.imgsz,
        simplify=True,
        opset=17,
        end2end=True,   # strips one-to-many head; output0 = [1, 300, 6]
    )

    onnx_src = pathlib.Path(args.weights).with_suffix(".onnx")
    if not onnx_src.exists():
        # ultralytics may put it next to the .pt with a different name
        candidates = list(pathlib.Path(args.weights).parent.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"ONNX file not found near {args.weights}")
        onnx_src = candidates[0]

    # Verify output shape
    m = onnx.load(str(onnx_src))
    for o in m.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"  ONNX output: {o.name}  {dims}")
        if o.name == "output0":
            assert len(dims) == 3 and dims[2] == 6, (
                f"Unexpected shape {dims}. Expected [1, N, 6]. "
                "Make sure end2end=True and YOLO26 is installed."
            )
            assert dims[1] > 0, "max_det must be > 0"

    dst_onnx = out_dir / f"yolo26_{args.imgsz}.onnx"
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

    print(f"[export_yolo26] Building TRT engine...")
    subprocess.run(cmd, check=True)
    print(f"  Engine: {engine_path}")

    print(f"\nDone. Update profile.json:")
    print(f'  "yolo26": {{"onnx_path": "models/yolo26_{args.imgsz}.onnx", "input_size": [{args.imgsz}, {args.imgsz}], ...}}')


if __name__ == "__main__":
    main()
