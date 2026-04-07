"""Download YOLO11n and export to ONNX at 416 and 640.

Usage:
    python download_yolo11n.py [--output_dir ../profiles/example/models]
"""
import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Download YOLO11n + export ONNX")
    parser.add_argument("--output_dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent / "profiles" / "example" / "models"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[416, 640])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading YOLO11n...")
    model = YOLO("yolo11n.pt")

    # Save the .pt file
    pt_dest = output_dir / "yolo11n.pt"
    if not pt_dest.exists():
        import shutil
        # ultralytics downloads to current dir or cache
        downloaded = Path("yolo11n.pt")
        if downloaded.exists():
            shutil.copy2(downloaded, pt_dest)
            print(f"  Saved: {pt_dest}")

    for size in args.sizes:
        out_name = f"yolo11n_{size}.onnx"
        out_path = output_dir / out_name

        print(f"\nExporting YOLO11n at {size}x{size}...")
        model.export(
            format="onnx",
            imgsz=size,
            simplify=True,
            opset=17,
        )

        # Move the default output to our naming convention
        default_onnx = Path("yolo11n.onnx")
        if default_onnx.exists():
            default_onnx.rename(out_path)
        else:
            # Check next to the .pt
            alt = pt_dest.with_suffix(".onnx")
            if alt.exists():
                alt.rename(out_path)

        if out_path.exists():
            print(f"  Exported: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"  WARNING: Expected output not found at {out_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
