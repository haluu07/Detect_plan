"""
Script chuan bi du lieu Object Detection 1-lop ('leaf') tu PlantDoc-Object-Detection-Dataset
de phuc vu Stage 1 (Leaf Detector) trong he thong 2-Stage:
  Stage 1: YOLO phat hien tat ca la/cay trong anh (class 0: leaf)
  Stage 2: ConvNeXt-Tiny phan loai tung la la BENH hay KHOE MANH + ten benh cu the

Dau ra tai data/plantdoc_det_yolo/:
- images/{train,val,test}/
- labels/{train,val,test}/ (dinh dang YOLO: 0 cx cy w h)
- data.yaml
- test_annotations.csv (Ground-truth bbox + nhan benh/khoe de danh gia he thong 2-Stage)
"""

import os
import sys
import json
import shutil
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "plantdoc_detection"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "plantdoc_det_yolo"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "class_mapping.json"

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def find_split_dir(raw_dir: Path, split_names: tuple):
    """Tim thu muc chua anh cua split (TRAIN/train hoac TEST/test)"""
    for cand in [raw_dir] + sorted([p for p in raw_dir.rglob("*") if p.is_dir()]):
        if cand.name.lower() in split_names:
            return cand
    return None


def find_label_csv(raw_dir: Path, keywords: tuple):
    """Tim file CSV nhan (train_labels.csv hoac test_labels.csv)"""
    for p in sorted(raw_dir.rglob("*.csv")):
        name_low = p.name.lower()
        if any(k in name_low for k in keywords):
            return p
    return None


def build_image_index(img_dir: Path) -> dict:
    """Tao dict anh xa filename (va lowercase) -> Path"""
    index = {}
    if not img_dir or not img_dir.exists():
        return index
    for p in img_dir.rglob("*"):
        if p.is_file() and p.suffix in VALID_IMAGE_EXTENSIONS:
            index[p.name] = p
            index[p.name.lower()] = p
    return index


def map_raw_class_to_pv(raw_class: str, pd_map: dict, normalized_map: dict) -> str:
    """Anh xa ten class trong PlantDoc Detection sang ten lop chuan PlantVillage"""
    if not isinstance(raw_class, str):
        return ""
    if raw_class in pd_map:
        return pd_map[raw_class]
    clean = raw_class.lower().replace("_", " ").strip()
    if clean in normalized_map:
        return normalized_map[clean]
    for k in sorted(normalized_map.keys(), key=len, reverse=True):
        if k in clean or clean in k:
            return normalized_map[k]
    return raw_class


def parse_xml_annotations(split_dir: Path, img_index: dict) -> pd.DataFrame:
    """Fallback doc cac file Pascal VOC .xml neu khong co file CSV"""
    records = []
    for xml_path in sorted(split_dir.rglob("*.xml")):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            fname = root.findtext("filename") or ""
            if fname not in img_index and fname.lower() not in img_index:
                # Thu tim anh cung stem voi file xml
                matched = None
                for ext in VALID_IMAGE_EXTENSIONS:
                    cand = xml_path.with_suffix(ext)
                    if cand.exists():
                        matched = cand
                        fname = cand.name
                        break
                if matched is None:
                    continue
            size = root.find("size")
            w = float(size.findtext("width", "0")) if size is not None else 0.0
            h = float(size.findtext("height", "0")) if size is not None else 0.0
            for obj in root.findall("object"):
                cls_name = obj.findtext("name", "").strip()
                bnd = obj.find("bndbox")
                if bnd is None:
                    continue
                xmin = float(bnd.findtext("xmin", "0"))
                ymin = float(bnd.findtext("ymin", "0"))
                xmax = float(bnd.findtext("xmax", "0"))
                ymax = float(bnd.findtext("ymax", "0"))
                records.append({
                    "filename": fname,
                    "width": w,
                    "height": h,
                    "class": cls_name,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                })
        except Exception as e:
            print(f"[CANH BAO] Loi doc XML {xml_path}: {e}")
    return pd.DataFrame(records)


def load_split_annotations(raw_dir: Path, split_dir: Path, csv_keywords: tuple, img_index: dict) -> pd.DataFrame:
    """Doc annotation tu CSV hoac fallback Pascal VOC XML"""
    csv_path = find_label_csv(raw_dir, csv_keywords)
    if csv_path is not None and csv_path.exists():
        print(f"[+] Doc annotation CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        # Chuan hoa ten cot phong truong hop viet hoa/khoang trang
        df.columns = [c.strip().lower() for c in df.columns]
        return df
    print(f"[!] Khong thay CSV ({csv_keywords}), thu doc Pascal VOC XML trong {split_dir}...")
    return parse_xml_annotations(split_dir, img_index)


def clean_annotations(df: pd.DataFrame, img_index: dict, pd_map: dict, normalized_map: dict) -> pd.DataFrame:
    """Kiem tra file anh ton tai, clamp toa do bbox, loai bo box hong & trung lap"""
    if df is None or len(df) == 0:
        return pd.DataFrame()

    cleaned = []
    seen_boxes = set()
    img_size_cache = {}

    for _, row in df.iterrows():
        fname = str(row["filename"]).strip()
        img_path = img_index.get(fname) or img_index.get(fname.lower())
        if img_path is None or not img_path.exists():
            continue

        key_path = str(img_path)
        w = float(row.get("width", 0) or 0)
        h = float(row.get("height", 0) or 0)
        if w <= 0 or h <= 0:
            if key_path not in img_size_cache:
                try:
                    with Image.open(img_path) as im:
                        img_size_cache[key_path] = im.size
                except Exception:
                    continue
            w, h = img_size_cache[key_path]

        try:
            xmin = max(0.0, min(float(row["xmin"]), w))
            ymin = max(0.0, min(float(row["ymin"]), h))
            xmax = max(0.0, min(float(row["xmax"]), w))
            ymax = max(0.0, min(float(row["ymax"]), h))
        except Exception:
            continue

        if xmax <= xmin + 1.0 or ymax <= ymin + 1.0:
            continue

        dedup_key = (img_path.name, round(xmin, 1), round(ymin, 1), round(xmax, 1), round(ymax, 1), str(row.get("class", "")))
        if dedup_key in seen_boxes:
            continue
        seen_boxes.add(dedup_key)

        raw_cls = str(row.get("class", "leaf")).strip()
        mapped_cls = map_raw_class_to_pv(raw_cls, pd_map, normalized_map)
        is_diseased = 0 if "healthy" in mapped_cls.lower() else 1

        cleaned.append({
            "src_path": str(img_path.resolve()),
            "filename": img_path.name,
            "width": int(round(w)),
            "height": int(round(h)),
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "raw_class": raw_cls,
            "mapped_pv_class": mapped_cls,
            "is_diseased": is_diseased,
        })

    return pd.DataFrame(cleaned)


def write_yolo_split(df: pd.DataFrame, filenames: list, out_dir: Path, split_name: str):
    """Ghi anh va file label .txt chuan YOLO (1 class: 0 = leaf)"""
    img_out = out_dir / "images" / split_name
    lbl_out = out_dir / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    grouped = {k: g for k, g in df.groupby("filename")}
    written_imgs = 0
    written_boxes = 0
    out_records = []

    for fname in filenames:
        sub = grouped.get(fname)
        if sub is None or len(sub) == 0:
            continue
        src_path = Path(sub.iloc[0]["src_path"])
        dst_img = img_out / src_path.name
        shutil.copy2(src_path, dst_img)

        lbl_path = lbl_out / f"{src_path.stem}.txt"
        lines = []
        for _, r in sub.iterrows():
            w, h = float(r["width"]), float(r["height"])
            cx = ((r["xmin"] + r["xmax"]) / 2.0) / w
            cy = ((r["ymin"] + r["ymax"]) / 2.0) / h
            bw = (r["xmax"] - r["xmin"]) / w
            bh = (r["ymax"] - r["ymin"]) / h
            cx = min(max(cx, 0.0), 1.0)
            cy = min(max(cy, 0.0), 1.0)
            bw = min(max(bw, 0.0), 1.0)
            bh = min(max(bh, 0.0), 1.0)
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            written_boxes += 1

            out_records.append({
                "image_path": str(dst_img.resolve()),
                "filename": src_path.name,
                "width": int(r["width"]),
                "height": int(r["height"]),
                "xmin": float(r["xmin"]),
                "ymin": float(r["ymin"]),
                "xmax": float(r["xmax"]),
                "ymax": float(r["ymax"]),
                "raw_class": r["raw_class"],
                "mapped_pv_class": r["mapped_pv_class"],
                "is_diseased": int(r["is_diseased"]),
            })

        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        written_imgs += 1

    return written_imgs, written_boxes, pd.DataFrame(out_records)


def main():
    parser = argparse.ArgumentParser(description="Chuan bi YOLO 1-class Leaf Detection dataset")
    parser.add_argument("--raw_dir", type=str, default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)

    if not raw_dir.exists():
        print(f"[-] Khong tim thay thu muc {raw_dir}. Hay chay `python scripts/download_datasets.py` truoc!")
        sys.exit(1)

    with open(args.config, "r", encoding="utf-8") as f:
        mapping_cfg = json.load(f)
    pd_map = mapping_cfg.get("plantdoc_to_plantvillage", {})
    normalized_map = {k.lower().replace("_", " ").strip(): v for k, v in pd_map.items()}

    train_dir = find_split_dir(raw_dir, ("train",))
    test_dir = find_split_dir(raw_dir, ("test",))
    if train_dir is None or test_dir is None:
        raise FileNotFoundError(f"Khong tim thay thu muc TRAIN/TEST trong {raw_dir}")

    train_idx = build_image_index(train_dir)
    test_idx = build_image_index(test_dir)
    # Neu anh nam chung hoac ten file can fallback sang toan bo raw_dir
    if len(train_idx) == 0:
        train_idx = build_image_index(raw_dir)
    if len(test_idx) == 0:
        test_idx = build_image_index(raw_dir)

    raw_train_df = load_split_annotations(raw_dir, train_dir, ("train",), train_idx)
    raw_test_df = load_split_annotations(raw_dir, test_dir, ("test",), test_idx)

    train_df = clean_annotations(raw_train_df, train_idx, pd_map, normalized_map)
    test_df = clean_annotations(raw_test_df, test_idx, pd_map, normalized_map)

    if len(train_df) == 0 or len(test_df) == 0:
        raise RuntimeError(f"Khong doc duoc du lieu bounding box hop le trong {raw_dir}")

    # Tach train/val theo tung anh de khong ro ri box trong cung 1 anh
    unique_train_files = sorted(train_df["filename"].unique().tolist())
    if len(unique_train_files) >= 4 and args.val_ratio > 0:
        tr_files, val_files = train_test_split(unique_train_files, test_size=args.val_ratio, random_state=args.seed)
    else:
        tr_files, val_files = unique_train_files, []
    te_files = sorted(test_df["filename"].unique().tolist())

    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_tr_img, n_tr_box, _ = write_yolo_split(train_df, tr_files, out_dir, "train")
    n_val_img, n_val_box, _ = write_yolo_split(train_df, val_files, out_dir, "val")
    n_te_img, n_te_box, test_ann_df = write_yolo_split(test_df, te_files, out_dir, "test")

    test_ann_path = out_dir / "test_annotations.csv"
    test_ann_df.to_csv(test_ann_path, index=False)

    # Ghi data.yaml
    data_yaml_path = out_dir / "data.yaml"
    yaml_content = (
        f"path: {out_dir.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: {'images/val' if n_val_img > 0 else 'images/train'}\n"
        f"test: images/test\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: leaf\n"
    )
    with open(data_yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)

    # Thong ke anh da la & anh lan lon benh + khoe trong tap Test
    per_img_stats = test_ann_df.groupby("filename").agg(
        n_boxes=("is_diseased", "count"),
        n_diseased=("is_diseased", "sum"),
    )
    per_img_stats["n_healthy"] = per_img_stats["n_boxes"] - per_img_stats["n_diseased"]
    multi_leaf_imgs = int((per_img_stats["n_boxes"] > 1).sum())
    mixed_health_imgs = int(((per_img_stats["n_diseased"] > 0) & (per_img_stats["n_healthy"] > 0)).sum())

    print("\n" + "=" * 70)
    print(" HOAN TAT CHUAN BI DU LIEU YOLO 1-CLASS LEAF DETECTION")
    print("=" * 70)
    print(f" - Train: {n_tr_img} anh | {n_tr_box} bounding boxes")
    print(f" - Val:   {n_val_img} anh | {n_val_box} bounding boxes")
    print(f" - Test:  {n_te_img} anh | {n_te_box} bounding boxes")
    print(f"   + So anh Test co nhieu la (>=2 boxes):        {multi_leaf_imgs}")
    print(f"   + So anh Test co CA la BENH lan la KHOE:      {mixed_health_imgs}")
    print(f" - data.yaml:            {data_yaml_path.resolve()}")
    print(f" - test_annotations.csv: {test_ann_path.resolve()}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
