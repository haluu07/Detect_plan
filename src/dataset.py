"""
Module dinh nghia PyTorch Dataset va Data Transforms cho PlantVillage & PlantDoc.
Ho tro da che do thuc nghiem:
- lab_to_field: Train PlantVillage (Lab) -> Test PlantDoc (Field)
- field_to_lab: Train PlantDoc (Field) -> Test PlantVillage Shared (Lab)
- mixed_naive: Tron thang Lab + Field (giu nguyen ty le goc)
- mixed_balanced: Tron Lab + Field co WeightedRandomSampler can bang ty le mien
"""

import os
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

# Thong so chuan hoa ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(img_size=224, strong_aug=False):
    """
    Data Augmentation cho tap huan luyen:
    - strong_aug=False: Baseline augmentation (Resize, RandomCrop, RandomHorizontalFlip)
    - strong_aug=True: Strong Domain Generalization Augmentation (RandAugment, ColorJitter, RandomErasing)
    """
    if strong_aug:
        return T.Compose([
            T.Resize((int(img_size * 1.15), int(img_size * 1.15))),
            T.RandomCrop((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.3),
            T.RandomRotation(degrees=30),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            T.RandAugment(num_ops=2, magnitude=9),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            T.RandomErasing(p=0.2, scale=(0.02, 0.2), value="random")
        ])
    else:
        return T.Compose([
            T.Resize((int(img_size * 1.15), int(img_size * 1.15))),
            T.RandomCrop((img_size, img_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])


def get_test_transforms(img_size=224):
    """Transform chuan cho Validation va Test (ca In-domain va Cross-domain)"""
    return T.Compose([
        T.Resize((int(img_size * 1.14), int(img_size * 1.14))),
        T.CenterCrop((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


class PlantCSVDataset(Dataset):
    """Dataset doc tu metadata CSV tao boi prepare_datasets.py."""
    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform

        valid_indices = [
            idx for idx, row in self.df.iterrows() if os.path.exists(str(row["image_path"]))
        ]
        if len(valid_indices) < len(self.df):
            print(f"[CANH BAO] Loc bo {len(self.df) - len(valid_indices)} anh khong ton tai trong {csv_file}")
            self.df = self.df.iloc[valid_indices].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["image_path"]
        label = int(row["label_idx"])

        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"[LOI ANH] Khong doc duoc {img_path}: {e}")
            image = Image.new("RGB", (224, 224), (0, 0, 0))

        if self.transform is not None:
            image = self.transform(image)

        return image, label, img_path


def _make_eval_loader(csv_path: Path, transform, batch_size: int, num_workers: int, pin_mem: bool):
    if csv_path is None or not csv_path.exists():
        return None
    ds = PlantCSVDataset(csv_path, transform=transform)
    if len(ds) == 0:
        return None
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem
    )


def _build_balanced_sampler(train_ds: PlantCSVDataset, field_ratio: float, seed: int):
    """Tao WeightedRandomSampler can bang ty le giua PlantVillage (Lab) va PlantDoc (Field)."""
    if "domain" not in train_ds.df.columns:
        return None
    domains = train_ds.df["domain"].astype(str).tolist()
    n_field = sum(1 for d in domains if "plantdoc" in d.lower() or "field" in d.lower())
    n_lab = len(domains) - n_field
    if n_field == 0 or n_lab == 0:
        return None

    field_ratio = min(max(float(field_ratio), 0.05), 0.95)
    w_field = field_ratio / n_field
    w_lab = (1.0 - field_ratio) / n_lab
    weights = [w_field if ("plantdoc" in d.lower() or "field" in d.lower()) else w_lab for d in domains]

    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(train_ds),
        replacement=True,
        generator=gen
    )


def build_dataloaders(
    processed_dir="data/processed",
    batch_size=64,
    num_workers=4,
    img_size=224,
    strong_aug=False,
    experiment_mode="lab_to_field",
    shared_classes_only=False,
    field_ratio=0.5,
    seed=42,
):
    processed_path = Path(processed_dir)
    train_tf = get_train_transforms(img_size=img_size, strong_aug=strong_aug)
    eval_tf = get_test_transforms(img_size=img_size)
    pin_mem = torch.cuda.is_available()

    # Chon CSV train/val theo che do thuc nghiem
    suffix = "_shared" if shared_classes_only else ""
    if experiment_mode == "lab_to_field":
        train_csv = processed_path / f"plantvillage_train{suffix}.csv"
        val_csv = processed_path / f"plantvillage_val{suffix}.csv"
    elif experiment_mode == "field_to_lab":
        train_csv = processed_path / "plantdoc_train.csv"
        val_csv = processed_path / "plantdoc_val.csv"
    elif experiment_mode in ("mixed_naive", "mixed_balanced"):
        train_csv = processed_path / f"mixed_train{suffix}.csv"
        val_csv = processed_path / f"mixed_val{suffix}.csv"
    else:
        raise ValueError(f"Khong ho tro experiment_mode='{experiment_mode}'")

    loaders = {}

    if train_csv.exists():
        train_ds = PlantCSVDataset(train_csv, transform=train_tf)
        sampler = None
        shuffle = True
        if experiment_mode == "mixed_balanced":
            sampler = _build_balanced_sampler(train_ds, field_ratio=field_ratio, seed=seed)
            if sampler is not None:
                shuffle = False
                print(f"[+] Kich hoat Domain-Balanced Sampler (target field_ratio={field_ratio:.2f}) tren {len(train_ds)} mau train.")
        loaders["train"] = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=(len(train_ds) >= batch_size),
        )

    val_loader = _make_eval_loader(val_csv, eval_tf, batch_size, num_workers, pin_mem)
    if val_loader is not None:
        loaders["val"] = val_loader

    # Cac tap test chuan hoa co dinh de so sanh cong bang
    test_lab_csv = processed_path / "plantvillage_test.csv"
    test_lab_shared_csv = processed_path / "plantvillage_test_shared.csv"
    test_field_csv = processed_path / "plantdoc_test.csv"
    if not test_field_csv.exists():
        test_field_csv = processed_path / "plantdoc_cross_domain_test.csv"

    test_lab_loader = _make_eval_loader(test_lab_csv, eval_tf, batch_size, num_workers, pin_mem)
    if test_lab_loader is not None:
        loaders["test_lab"] = test_lab_loader

    test_lab_shared_loader = _make_eval_loader(test_lab_shared_csv, eval_tf, batch_size, num_workers, pin_mem)
    if test_lab_shared_loader is not None:
        loaders["test_lab_shared"] = test_lab_shared_loader

    test_field_loader = _make_eval_loader(test_field_csv, eval_tf, batch_size, num_workers, pin_mem)
    if test_field_loader is not None:
        loaders["test_field"] = test_field_loader

    # Alias tuong thich nguoc theo tung chieu thuc nghiem
    if experiment_mode == "field_to_lab":
        if "test_field" in loaders:
            loaders["test_indomain"] = loaders["test_field"]
        if "test_lab_shared" in loaders:
            loaders["test_crossdomain"] = loaders["test_lab_shared"]
        elif "test_lab" in loaders:
            loaders["test_crossdomain"] = loaders["test_lab"]
    else:
        if shared_classes_only and "test_lab_shared" in loaders:
            loaders["test_indomain"] = loaders["test_lab_shared"]
        elif "test_lab" in loaders:
            loaders["test_indomain"] = loaders["test_lab"]
        if "test_field" in loaders:
            loaders["test_crossdomain"] = loaders["test_field"]

    return loaders
