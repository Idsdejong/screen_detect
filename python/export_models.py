"""Export YOLO .pt models to ONNX at specified resolutions.

Usage:
    python export_models.py --models_dir ../profiles/example/models --sizes 416 640
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def export(pt_path: Path, size: int, output_dir: Path):
    model = YOLO(str(pt_path))
    stem = pt_path.stem
    out_name = f"{stem}_{size}.onnx"
    out_path = output_dir / out_name

    model.export(
        format="onnx",
        imgsz=size,
        simplify=True,
        opset=17,
    )

    # ultralytics puts the ONNX next to the .pt with the default name
    default_onnx = pt_path.with_suffix(".onnx")
    if default_onnx.exists() and default_onnx != out_path:
        default_onnx.rename(out_path)

    print(f"  Exported: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Export YOLO .pt → ONNX")
    parser.add_argument("--models_dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "profiles" / "example" / "models"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[416, 640])
    parser.add_argument("--filter", type=str, default=None,
                        help="Only export .pt files matching this substring")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    pt_files = sorted(models_dir.glob("*.pt"))

    if args.filter:
        pt_files = [p for p in pt_files if args.filter in p.stem]

    if not pt_files:
        print(f"No .pt files found in {models_dir}")
        return

    print(f"Found {len(pt_files)} .pt file(s) in {models_dir}")
    for pt in pt_files:
        for size in args.sizes:
            print(f"\nExporting {pt.name} at {size}x{size}...")
            export(pt, size, models_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
