"""
Script chuan bi, chuan hoa va tao bo chia tap Train/Val/Test cho:
1. PlantVillage (Lab / In-Domain): 70% train, 15% val, 15% test
2. PlantDoc (Field / Cross-Domain): Ton trong cau truc train/test goc (khong ro ri du lieu),
   chia plantdoc_train (85% cua train/), plantdoc_val (15% cua train/), va plantdoc_test (test/ goc)
3. Shared Classes (Cac lop giao nhau giua Lab va Field): Phuc vu danh gia cong bang chieu nguoc Field -> Lab
4. Mixed-Domain Splits: Tron PlantVillage_train + PlantDoc_train (tuyet doi khong tron tap test!)

Dau ra tai data/processed/:
- plantvillage_train.csv, plantvillage_val.csv, plantvillage_test.csv
- plantvillage_train_shared.csv, plantvillage_val_shared.csv, plantvillage_test_shared.csv
- plantdoc_train.csv, plantdoc_val.csv, plantdoc_test.csv, plantdoc_cross_domain_test.csv
- mixed_train.csv, mixed_val.csv, mixed_train_shared.csv, mixed_val_shared.csv
- classes.json, shared_classes.json
"""

import os
import sys
import json
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "class_mapping.json"
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def find_plantvillage_root(raw_dir: Path) -> Path:
    """Tim thu muc thuc su chua 38 folder lop cua PlantVillage"""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc: {raw_dir}")

    candidates = [raw_dir] + list(raw_dir.glob("**/"))
    for cand in candidates:
        subdirs = [d for d in cand.iterdir() if d.is_dir() and not d.name.startswith(".")]
        has_apple = any("Apple" in d.name for d in subdirs)
        has_tomato = any("Tomato" in d.name for d in subdirs)
        if (has_apple or has_tomato) and len(subdirs) >= 15:
            color_sub = cand / "color"
            if color_sub.exists() and color_sub.is_dir():
                return color_sub
            return cand
    return raw_dir


def find_plantdoc_root(raw_dir: Path) -> Path:
    """Tim thu muc goc chua train/test hoac cac folder lop cua PlantDoc"""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc: {raw_dir}")

    # Uu tien thu muc co chua ca 'train' va 'test'
    candidates = [raw_dir] + sorted(list(raw_dir.glob("**/")), key=lambda p: len(p.parts))
    for cand in candidates:
        subdirs_lower = {d.name.lower(): d for d in cand.iterdir() if d.is_dir() and not d.name.startswith(".")}
        if "train" in subdirs_lower and "test" in subdirs_lower:
            return cand

    for cand in candidates:
        subdirs = [d for d in cand.iterdir() if d.is_dir() and not d.name.startswith(".")]
        has_leaf = any("leaf" in d.name.lower() or "blight" in d.name.lower() for d in subdirs)
        if has_leaf and len(subdirs) >= 10:
            return cand
    return raw_dir


def safe_stratified_split(df: pd.DataFrame, test_size: float, seed: int = 42):
    """
    Chia DataFrame co phan tang (stratified) mot cach an toan:
    - Cac lop co it hon 2 mau se duoc dua truc tiep vao tap train de khong gay loi train_test_split.
    - Neu so mau test/val du kien nho hon so lop, tu dong fallback sang chia ngau nhien.
    """
    if len(df) == 0 or test_size <= 0:
        return df.reset_index(drop=True), df.iloc[0:0].copy()

    counts = df["label_idx"].value_counts()
    rare_labels = counts[counts < 2].index.tolist()

    rare_df = df[df["label_idx"].isin(rare_labels)]
    common_df = df[~df["label_idx"].isin(rare_labels)]

    if len(common_df) < 2:
        return df.reset_index(drop=True), df.iloc[0:0].copy()

    n_test_expected = int(round(len(common_df) * test_size))
    n_classes = common_df["label_idx"].nunique()

    if n_test_expected >= n_classes and (len(common_df) - n_test_expected) >= n_classes:
        train_common, test_common = train_test_split(
            common_df, test_size=test_size, random_state=seed, stratify=common_df["label_idx"]
        )
    else:
        train_common, test_common = train_test_split(
            common_df, test_size=test_size, random_state=seed, stratify=None
        )

    train_out = pd.concat([train_common, rare_df], ignore_index=True)
    test_out = test_common.reset_index(drop=True)
    return train_out, test_out


def prepare_plantvillage(pv_root: Path, output_dir: Path, val_ratio=0.15, test_ratio=0.15, seed=42):
    print(f"\n[*] Dang quet PlantVillage tai: {pv_root}")
    class_dirs = sorted([d for d in pv_root.iterdir() if d.is_dir() and not d.name.startswith(".")])

    classes = [d.name for d in class_dirs]
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

    records = []
    for cls_name in classes:
        cls_dir = pv_root / cls_name
        cls_id = class_to_idx[cls_name]
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix in VALID_IMAGE_EXTENSIONS:
                records.append({
                    "image_path": str(img_path.resolve()),
                    "label_name": cls_name,
                    "label_idx": cls_id,
                    "domain": "PlantVillage"
                })

    if len(records) == 0:
        print("\n" + "!" * 75)
        print(f"[LỖI: KHÔNG TÌM THẤY ẢNH PLANTVILLAGE TRONG {pv_root}]")
        print("Nguyên nhân: Thư mục data/plantvillage đang trống hoặc chưa giải nén đúng!")
        print("Giải pháp: Hãy chạy `python scripts/download_datasets.py` hoặc đặt dữ liệu vào data/plantvillage.")
        print("!" * 75 + "\n")
        sys.exit(1)

    df = pd.DataFrame(records)
    print(f"[OK] Tim thay tong cong {len(df)} anh PlantVillage tren {len(classes)} lop.")

    train_df, temp_df = safe_stratified_split(df, test_size=(val_ratio + test_ratio), seed=seed)
    val_weight = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = safe_stratified_split(temp_df, test_size=(1.0 - val_weight), seed=seed)

    print(f"    - Lab Train set: {len(train_df)} anh")
    print(f"    - Lab Val set:   {len(val_df)} anh")
    print(f"    - Lab Test set:  {len(test_df)} anh (In-Domain Evaluation)")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "plantvillage_train.csv", index=False)
    val_df.to_csv(output_dir / "plantvillage_val.csv", index=False)
    test_df.to_csv(output_dir / "plantvillage_test.csv", index=False)

    with open(output_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump({
            "classes": classes,
            "class_to_idx": class_to_idx,
            "num_classes": len(classes)
        }, f, indent=2, ensure_ascii=False)

    return class_to_idx, classes, train_df, val_df, test_df


def _match_plantdoc_folder(folder_name: str, pd_map: dict, normalized_map: dict):
    """Map ten thu muc PlantDoc sang ten lop PlantVillage"""
    if folder_name in pd_map:
        return pd_map[folder_name]
    clean_folder = folder_name.lower().replace("_", " ").strip()
    if clean_folder in normalized_map:
        return normalized_map[clean_folder]
    # Partial match uu tien key dai nhat de tranh match nham
    for k in sorted(normalized_map.keys(), key=len, reverse=True):
        if k in clean_folder or clean_folder in k:
            return normalized_map[k]
    return None


def scan_plantdoc_dir(split_dir: Path, class_to_idx: dict, mapping_config: dict):
    """Quet cac thu muc lop ben trong mot thu muc split cua PlantDoc"""
    pd_map = mapping_config.get("plantdoc_to_plantvillage", {})
    normalized_map = {k.lower().replace("_", " ").strip(): v for k, v in pd_map.items()}

    records = []
    unmapped_folders = set()

    for folder in sorted(split_dir.glob("**/")):
        if not folder.is_dir() or folder == split_dir:
            continue
        folder_name = folder.name
        target_pv_class = _match_plantdoc_folder(folder_name, pd_map, normalized_map)

        if target_pv_class and target_pv_class in class_to_idx:
            pv_idx = class_to_idx[target_pv_class]
            for img_path in sorted(folder.iterdir()):
                if img_path.is_file() and img_path.suffix in VALID_IMAGE_EXTENSIONS:
                    records.append({
                        "image_path": str(img_path.resolve()),
                        "plantdoc_class": folder_name,
                        "label_name": target_pv_class,
                        "label_idx": pv_idx,
                        "domain": "PlantDoc"
                    })
        else:
            has_imgs = any(
                p.is_file() and p.suffix in VALID_IMAGE_EXTENSIONS for p in folder.iterdir()
            )
            if has_imgs:
                unmapped_folders.add(folder_name)

    return pd.DataFrame(records), unmapped_folders


def prepare_plantdoc(pd_root: Path, output_dir: Path, class_to_idx: dict, mapping_config: dict, seed: int = 42):
    print(f"\n[*] Dang quet PlantDoc tai: {pd_root}")
    subdirs_lower = {d.name.lower(): d for d in pd_root.iterdir() if d.is_dir() and not d.name.startswith(".")}

    all_unmapped = set()
    if "train" in subdirs_lower and "test" in subdirs_lower:
        print("[+] Phat hien cau truc goc PlantDoc gom train/ va test/ -> Tach nghiem ngat tranh ro ri du lieu.")
        raw_train_df, unmapped_tr = scan_plantdoc_dir(subdirs_lower["train"], class_to_idx, mapping_config)
        pd_test_df, unmapped_te = scan_plantdoc_dir(subdirs_lower["test"], class_to_idx, mapping_config)
        all_unmapped = unmapped_tr | unmapped_te

        if len(raw_train_df) == 0 or len(pd_test_df) == 0:
            print("[!] Canh bao: Tap train hoac test cua PlantDoc rong sau khi map.")
            return None, None, None

        # Chia train/ goc thanh 85% train va 15% val
        pd_train_df, pd_val_df = safe_stratified_split(raw_train_df, test_size=0.15, seed=seed)
    else:
        print("[!] Khong thay cau truc train/test rieng -> Chia Stratified 70/15/15 tren toan bo PlantDoc.")
        full_df, all_unmapped = scan_plantdoc_dir(pd_root, class_to_idx, mapping_config)
        if len(full_df) == 0:
            print("[!] Canh bao: Khong map duoc anh PlantDoc nao. Kiem tra lai configs/class_mapping.json")
            return None, None, None
        pd_train_df, temp_df = safe_stratified_split(full_df, test_size=0.30, seed=seed)
        pd_val_df, pd_test_df = safe_stratified_split(temp_df, test_size=0.50, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd_train_df.to_csv(output_dir / "plantdoc_train.csv", index=False)
    pd_val_df.to_csv(output_dir / "plantdoc_val.csv", index=False)
    pd_test_df.to_csv(output_dir / "plantdoc_test.csv", index=False)
    # Giu ten file tuong thich nguoc, nhung dam bao la tap test thuc dia chua tung thay
    pd_test_df.to_csv(output_dir / "plantdoc_cross_domain_test.csv", index=False)

    total_pd = len(pd_train_df) + len(pd_val_df) + len(pd_test_df)
    all_pd_classes = sorted(
        set(pd_train_df["label_idx"]) | set(pd_val_df["label_idx"]) | set(pd_test_df["label_idx"])
    )
    print(f"[OK] Da map thanh cong {total_pd} anh PlantDoc vao {len(all_pd_classes)} lop giao nhau voi PlantVillage:")
    print(f"    - Field Train set: {len(pd_train_df)} anh")
    print(f"    - Field Val set:   {len(pd_val_df)} anh")
    print(f"    - Field Test set:  {len(pd_test_df)} anh (Held-out Cross-Domain Test)")

    if all_unmapped:
        print(f"[INFO] Cac thu muc PlantDoc chua duoc map: {sorted(list(all_unmapped))[:8]}")

    return pd_train_df, pd_val_df, pd_test_df


def prepare_shared_and_mixed_splits(
    output_dir: Path,
    classes: list,
    pv_train_df: pd.DataFrame,
    pv_val_df: pd.DataFrame,
    pv_test_df: pd.DataFrame,
    pd_train_df: pd.DataFrame,
    pd_val_df: pd.DataFrame,
    pd_test_df: pd.DataFrame,
):
    """
    Tao cac tap du lieu dung chung (Shared Classes) cho chieu nguoc Field -> Lab
    va tap Tron du lieu (Mixed-Domain) giua Lab Train + Field Train (khong ro ri Test).
    """
    shared_label_indices = sorted(
        int(x) for x in (set(pd_train_df["label_idx"]) | set(pd_val_df["label_idx"]) | set(pd_test_df["label_idx"]))
    )
    shared_class_names = [classes[i] for i in shared_label_indices]

    with open(output_dir / "shared_classes.json", "w", encoding="utf-8") as f:
        json.dump({
            "shared_label_indices": shared_label_indices,
            "shared_class_names": shared_class_names,
            "num_shared_classes": len(shared_label_indices)
        }, f, indent=2, ensure_ascii=False)

    # Loc PlantVillage theo cac lop giao nhau de danh gia cong bang Field -> Lab
    pv_train_shared = pv_train_df[pv_train_df["label_idx"].isin(shared_label_indices)].reset_index(drop=True)
    pv_val_shared = pv_val_df[pv_val_df["label_idx"].isin(shared_label_indices)].reset_index(drop=True)
    pv_test_shared = pv_test_df[pv_test_df["label_idx"].isin(shared_label_indices)].reset_index(drop=True)

    pv_train_shared.to_csv(output_dir / "plantvillage_train_shared.csv", index=False)
    pv_val_shared.to_csv(output_dir / "plantvillage_val_shared.csv", index=False)
    pv_test_shared.to_csv(output_dir / "plantvillage_test_shared.csv", index=False)

    # Tron du lieu Train va Val (chi dung tap Train/Val, giu nguyen Test doc lap)
    cols = ["image_path", "label_name", "label_idx", "domain"]
    mixed_train = pd.concat([pv_train_df[cols], pd_train_df[cols]], ignore_index=True)
    mixed_val = pd.concat([pv_val_df[cols], pd_val_df[cols]], ignore_index=True)

    mixed_train_shared = pd.concat([pv_train_shared[cols], pd_train_df[cols]], ignore_index=True)
    mixed_val_shared = pd.concat([pv_val_shared[cols], pd_val_df[cols]], ignore_index=True)

    mixed_train.to_csv(output_dir / "mixed_train.csv", index=False)
    mixed_val.to_csv(output_dir / "mixed_val.csv", index=False)
    mixed_train_shared.to_csv(output_dir / "mixed_train_shared.csv", index=False)
    mixed_val_shared.to_csv(output_dir / "mixed_val_shared.csv", index=False)

    ratio = len(pv_train_df) / max(len(pd_train_df), 1)
    print("\n[+] THONG KE SHARED CLASSES & MIXED-DOMAIN SPLITS:")
    print(f"    - So lop giao nhau (Shared Classes): {len(shared_label_indices)} / {len(classes)}")
    print(f"    - Lab Test Shared (cho Field -> Lab): {len(pv_test_shared)} anh")
    print(f"    - Mixed Train (Lab + Field):         {len(mixed_train)} anh "
          f"(Lab={len(pv_train_df)}, Field={len(pd_train_df)}, Ty le lech={ratio:.1f}:1)")
    print(f"    - Mixed Val (Lab + Field):           {len(mixed_val)} anh")


def main():
    parser = argparse.ArgumentParser(description="Tien xu ly va mapping du lieu Lab, Field & Mixed")
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR))
    parser.add_argument("--output_dir", type=str, default=str(PROCESSED_DIR))
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data_dir)
    output_path = Path(args.output_dir)

    pv_raw = data_path / "plantvillage"
    pd_raw = data_path / "plantdoc"

    if not pv_raw.exists():
        print(f"[-] Chua co du lieu PlantVillage tai {pv_raw}. Hay chay `python scripts/download_datasets.py` truoc!")
        return

    pv_root = find_plantvillage_root(pv_raw)
    class_to_idx, classes, pv_train_df, pv_val_df, pv_test_df = prepare_plantvillage(
        pv_root, output_path, seed=args.seed
    )

    if pd_raw.exists():
        pd_root = find_plantdoc_root(pd_raw)
        with open(args.config, "r", encoding="utf-8") as f:
            mapping_config = json.load(f)
        pd_train_df, pd_val_df, pd_test_df = prepare_plantdoc(
            pd_root, output_path, class_to_idx, mapping_config, seed=args.seed
        )
        if pd_train_df is not None:
            prepare_shared_and_mixed_splits(
                output_path, classes,
                pv_train_df, pv_val_df, pv_test_df,
                pd_train_df, pd_val_df, pd_test_df
            )
    else:
        print(f"[!] Chua thay thu muc PlantDoc tai {pd_raw}. Bo qua buoc tao tap Field va Mixed.")


if __name__ == "__main__":
    main()
