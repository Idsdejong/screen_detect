#!/usr/bin/env python3
"""
Convert a Roboflow YOLO-format dataset to COCO JSON format for RF-DETR training.

RF-DETR requires COCO JSON annotations. Roboflow can export directly in COCO format
(recommended), but this script also handles the conversion from YOLO format if needed.

Input (Roboflow YOLOv8 format):
  dataset/
    images/{train,val}/   *.jpg
    labels/{train,val}/   *.txt  (class cx cy w h, normalized)
    data.yaml

Output (COCO format):
  dataset_coco/
    images/{train,val}/   *.jpg  (copied)
    annotations/
      train.json
      val.json

Usage:
  python convert_yolo_to_coco.py --src dataset/ --dst dataset_coco/ --split train
  python convert_yolo_to_coco.py --src dataset/ --dst dataset_coco/ --split val
"""
import argparse
import json
import pathlib
import shutil


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--src",   required=True, help="Root of YOLO dataset")
    p.add_argument("--dst",   required=True, help="Output COCO dataset root")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    return p.parse_args()


def load_class_names(data_yaml_path):
    try:
        import yaml
        with open(data_yaml_path) as f:
            d = yaml.safe_load(f)
        names = d.get("names", [])
        # Roboflow may use dict {0: "name"} or list ["name"]
        if isinstance(names, dict):
            return [names[k] for k in sorted(names)]
        return list(names)
    except Exception as e:
        print(f"[WARN] Could not read class names from data.yaml: {e}")
        return ["target"]


def get_image_size(path):
    try:
        from PIL import Image
        with Image.open(path) as img:
            return img.size  # (W, H)
    except Exception:
        # Fallback: try without PIL
        import struct, zlib
        with open(path, "rb") as f:
            sig = f.read(8)
            if sig[1:4] == b"PNG":
                f.read(4)  # length
                assert f.read(4) == b"IHDR"
                w = struct.unpack(">I", f.read(4))[0]
                h = struct.unpack(">I", f.read(4))[0]
                return w, h
        raise RuntimeError(f"Cannot read image size: {path}")


def main():
    args = parse()
    src   = pathlib.Path(args.src)
    dst   = pathlib.Path(args.dst)
    split = args.split

    class_names = load_class_names(src / "data.yaml")
    print(f"Classes: {class_names}")

    img_dir  = src / "images" / split
    lbl_dir  = src / "labels" / split
    dst_imgs = dst / "images" / split
    dst_ann  = dst / "annotations"
    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_ann.mkdir(parents=True, exist_ok=True)

    coco = {
        "info": {"description": f"Converted from YOLO format ({split})"},
        "images": [],
        "annotations": [],
        "categories": [],
    }
    for i, name in enumerate(class_names):
        coco["categories"].append({"id": i, "name": name, "supercategory": "object"})

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in img_extensions)

    if not img_paths:
        print(f"[ERROR] No images found in {img_dir}")
        return

    ann_id = 1
    skipped = 0
    for img_id, img_path in enumerate(img_paths, start=1):
        try:
            W, H = get_image_size(img_path)
        except Exception as e:
            print(f"[WARN] Skipping {img_path.name}: {e}")
            skipped += 1
            continue

        coco["images"].append({
            "id":        img_id,
            "file_name": img_path.name,
            "width":     W,
            "height":    H,
        })
        shutil.copy(img_path, dst_imgs / img_path.name)

        lbl_path = lbl_dir / img_path.with_suffix(".txt").name
        if not lbl_path.exists():
            continue

        for line in lbl_path.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])

            # Convert normalized cxcywh → absolute xyxy → COCO xywh
            x1   = (cx - bw / 2) * W
            y1   = (cy - bh / 2) * H
            w_px = bw * W
            h_px = bh * H
            area = w_px * h_px

            coco["annotations"].append({
                "id":          ann_id,
                "image_id":    img_id,
                "category_id": cls_id,
                "bbox":        [round(x1, 2), round(y1, 2), round(w_px, 2), round(h_px, 2)],
                "area":        round(area, 2),
                "iscrowd":     0,
            })
            ann_id += 1

    out_path = dst_ann / f"{split}.json"
    with open(out_path, "w") as f:
        json.dump(coco, f)

    n_img = len(coco["images"])
    n_ann = len(coco["annotations"])
    print(f"[{split}] {n_img} images, {n_ann} annotations → {out_path}")
    if skipped:
        print(f"  Skipped {skipped} images (unreadable)")


if __name__ == "__main__":
    main()
