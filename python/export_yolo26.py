#!/usr/bin/env python3
"""
Export trained YOLO26 .pt to NMS-free ONNX and verify output shape.

end2end=True strips the one-to-many training head, keeping only the one-to-one head.
Output: output0 [1, 300, 6]  — [x1, y1, x2, y2, conf, class_id] in model pixel coords.
"""
import pathlib
import shutil

from ultralytics import YOLO
import onnx

_ROOT   = pathlib.Path(__file__).resolve().parent.parent

WEIGHTS = _ROOT / "runs/yolo26/train5/weights/best.pt"
IMGSZ   = 640         # divisible by 32
PROFILE = _ROOT / "profiles/example"


def main():
    assert IMGSZ % 32 == 0, f"IMGSZ {IMGSZ} must be divisible by 32"

    out_dir = PROFILE / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export_yolo26] Exporting {WEIGHTS}  imgsz={IMGSZ}  end2end=True")
    model = YOLO(str(WEIGHTS))
    model.export(format="onnx", imgsz=IMGSZ, simplify=True, opset=17, end2end=True)

    onnx_src = WEIGHTS.with_suffix(".onnx")
    if not onnx_src.exists():
        candidates = list(WEIGHTS.parent.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"ONNX file not found near {WEIGHTS}")
        onnx_src = candidates[0]

    m = onnx.load(str(onnx_src))
    for o in m.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"  ONNX output: {o.name}  {dims}")
        if o.name == "output0":
            assert len(dims) == 3 and dims[2] == 6, (
                f"Unexpected shape {dims}. Expected [1, N, 6]. "
                "Make sure end2end=True and YOLO26 is installed."
            )

    dst_onnx = out_dir / f"yolo26_{IMGSZ}.onnx"
    shutil.copy(onnx_src, dst_onnx)
    print(f"\nDone. Saved: {dst_onnx}")
    print(f"Update profile.json: yolo26.onnx_path = models/yolo26_{IMGSZ}.onnx")


if __name__ == "__main__":
    main()
