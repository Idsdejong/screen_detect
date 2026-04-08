#!/usr/bin/env python3
"""
Convert a Roboflow YOLO-format dataset to COCO JSON format for RF-DETR training.

RF-DETR requires COCO JSON annotations. Roboflow can export directly in COCO format
(recommended), but this script also handles the conversion from YOLO format if needed.

Supports two common Roboflow export layouts automatically:
  Layout A (flat):      dataset/{split}/images/  dataset/{split}/labels/
  Layout B (nested):    dataset/images/{split}/  dataset/labels/{split}/

The split folder may be named "valid" (Roboflow default) or "val"; both are mapped
to "val" in the COCO output.

Output (COCO format):
  dataset_coco/
    images/{train,val}/   *.jpg  (copied)
    annotations/
      train.json
      val.json

Usage:
  python convert_yolo_to_coco.py --src dataset/ --dst dataset_coco/ --split train
  python convert_yolo_to_coco.py --src dataset/ --dst dataset_coco/ --split val
  python convert_yolo_to_coco.py --src dataset/ --dst dataset_coco/ --split all
"""
import argparse
import json
import pathlib
import shutil


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--src",   required=True, help="Root of YOLO dataset")
    p.add_argument("--dst",   required=True, help="Output COCO dataset root")
    p.add_argument("--split", default="all", choices=["train", "val", "test", "all"],
                   help="Split to convert, or 'all' to convert train+val")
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


def find_split_dirs(src: pathlib.Path, src_split: str):
    """Return (img_dir, lbl_dir) for a split, supporting both layout variants."""
    # Layout A: src/{split}/images/  src/{split}/labels/
    a_img = src / src_split / "images"
    a_lbl = src / src_split / "labels"
    if a_img.exists():
        return a_img, a_lbl
    # Layout B: src/images/{split}/  src/labels/{split}/
    b_img = src / "images" / src_split
    b_lbl = src / "labels" / src_split
    if b_img.exists():
        return b_img, b_lbl
    return None, None


def convert_split(src, dst, src_split, dst_split, class_names):
    img_dir, lbl_dir = find_split_dirs(src, src_split)
    if img_dir is None:
        print(f"[ERROR] Could not find images for split '{src_split}' in {src}")
        return

    dst_imgs = dst / "images" / dst_split
    dst_ann  = dst / "annotations"
    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_ann.mkdir(parents=True, exist_ok=True)

    coco = {
        "info": {"description": f"Converted from YOLO format ({dst_split})"},
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": n, "supercategory": "object"}
                       for i, n in enumerate(class_names)],
    }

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

            # Convert normalized cxcywh -> absolute COCO xywh
            x1   = (cx - bw / 2) * W
            y1   = (cy - bh / 2) * H
            w_px = bw * W
            h_px = bh * H

            coco["annotations"].append({
                "id":          ann_id,
                "image_id":    img_id,
                "category_id": cls_id,
                "bbox":        [round(x1, 2), round(y1, 2), round(w_px, 2), round(h_px, 2)],
                "area":        round(w_px * h_px, 2),
                "iscrowd":     0,
            })
            ann_id += 1

    out_path = dst_ann / f"{dst_split}.json"
    with open(out_path, "w") as f:
        json.dump(coco, f)

    n_img = len(coco["images"])
    n_ann = len(coco["annotations"])
    print(f"[{dst_split}] {n_img} images, {n_ann} annotations -> {out_path}")
    if skipped:
        print(f"  Skipped {skipped} images (unreadable)")


def main():
    args = parse()
    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)

    class_names = load_class_names(src / "data.yaml")
    print(f"Classes: {class_names}")

    # Roboflow names the validation split "valid"; map to COCO convention "val"
    if args.split == "all":
        splits = [("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")]
        seen_dst = set()
        for src_split, dst_split in splits:
            if dst_split in seen_dst:
                continue
            if find_split_dirs(src, src_split)[0] is not None:
                convert_split(src, dst, src_split, dst_split, class_names)
                seen_dst.add(dst_split)
    else:
        src_split = "valid" if args.split == "val" else args.split
        # Prefer "valid" folder, fall back to "val"
        if find_split_dirs(src, src_split)[0] is None and src_split == "valid":
            src_split = "val"
        convert_split(src, dst, src_split, args.split, class_names)


if __name__ == "__main__":
    main()
