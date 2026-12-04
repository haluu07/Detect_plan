"""
Module Supervised Domain Adaptation (Fine-Tuning - Unified 20 Epochs):
Thich ung mo hinh tu mien phong Lab (PlantVillage) sang mien Thuc dia (PlantDoc).
- Su dung plantdoc_train.csv de fine-tune nhe (LR = 3e-5)
- Chon checkpoint tot nhat (`best_adaptation_model.pth`) NGHIEM NGAT tren tap Validation (`plantdoc_val.csv`),
  tuyet doi khong dung `plantdoc_test.csv` de chon model (tranh Test Set Leakage).
- Danh gia checkpoint duoc chon tren ca Field Test (`plantdoc_test.csv`) va Lab Test (`plantvillage_test.csv`)
  tai CUNG mot epoch (`selected_epoch`) de bao cao chuan khoa hoc.
"""

import os
import json
import time
import random
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from sklearn.model_selection import train_test_split

from dataset import get_train_transforms, get_test_transforms
from models import get_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AdaptationDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        label = int(row["label_idx"])
        if self.transform:
            img = self.transform(img)
        return img, label, row["image_path"]


def evaluate_adaptation(model, dataloader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels, _ in dataloader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with autocast(enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct += outputs.argmax(dim=1).eq(labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), (correct / max(total, 1)) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Supervised Domain Adaptation Fine-tuning (Unified 20 Epochs)")
    parser.add_argument("--base_checkpoint", type=str, default="checkpoints/convnext_tiny_strongaug/best_indomain_model.pth")
    parser.add_argument("--model", type=str, default="convnext_tiny")
    parser.add_argument("--epochs", type=int, default=20, help="So epoch dong nhat (mac dinh: 20)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size nho de hoc ky mau thuc dia")
    parser.add_argument("--lr", type=float, default=3e-5, help="Learning rate nho de bao toan trong so Lab")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="checkpoints/convnext_domain_adaptation")
    parser.add_argument("--processed_dir", type=str, default="data/processed")
    args = parser.parse_args()

    set_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f"cuda:{args.gpu_id}")
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    print("\n" + "=" * 70)
    print(" SUPERVISED DOMAIN ADAPTATION (FINE-TUNING): LAB -> FIELD")
    print(f" Model nền tảng: {args.model.upper()} | Checkpoint gốc: {args.base_checkpoint}")
    print(f" Thiết bị: {device} | LR: {args.lr} | Epochs: {args.epochs} | Seed: {args.seed}")
    print(" Model Selection: plantdoc_val.csv (Validation-only, không rò rỉ Test Set)")
    print("=" * 70)

    processed_path = Path(args.processed_dir)
    classes_json = processed_path / "classes.json"
    with open(classes_json, "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    num_classes = len(classes)

    pd_train_csv = processed_path / "plantdoc_train.csv"
    pd_val_csv = processed_path / "plantdoc_val.csv"
    pd_test_csv = processed_path / "plantdoc_test.csv"

    if pd_train_csv.exists() and pd_val_csv.exists() and pd_test_csv.exists():
        adapt_train_df = pd.read_csv(pd_train_csv)
        adapt_val_df = pd.read_csv(pd_val_csv)
        adapt_test_df = pd.read_csv(pd_test_csv)
        print(
            f"[+] Su dung split chuan (khong ro ri): Train={len(adapt_train_df)} | "
            f"Val={len(adapt_val_df)} | Field Test={len(adapt_test_df)}"
        )
    elif pd_train_csv.exists() and pd_test_csv.exists():
        full_tr = pd.read_csv(pd_train_csv)
        adapt_train_df, adapt_val_df = train_test_split(
            full_tr, test_size=0.15, random_state=args.seed, stratify=full_tr["label_idx"]
        )
        adapt_test_df = pd.read_csv(pd_test_csv)
        print(
            f"[!] Khong thay plantdoc_val.csv -> Tach 85/15 tu plantdoc_train: "
            f"Train={len(adapt_train_df)} | Val={len(adapt_val_df)} | Field Test={len(adapt_test_df)}"
        )
    else:
        cross_csv = processed_path / "plantdoc_cross_domain_test.csv"
        if not cross_csv.exists():
            raise FileNotFoundError(f"Khong tim thay du lieu PlantDoc trong {processed_path}")
        df_full = pd.read_csv(cross_csv)
        tr_val_df, adapt_test_df = train_test_split(
            df_full, test_size=0.3, random_state=args.seed, stratify=df_full["label_idx"]
        )
        adapt_train_df, adapt_val_df = train_test_split(
            tr_val_df, test_size=0.2, random_state=args.seed, stratify=tr_val_df["label_idx"]
        )
        print(f"[!] Fallback split tu {cross_csv.name}: Train={len(adapt_train_df)} | Val={len(adapt_val_df)} | Test={len(adapt_test_df)}")

    train_tf = get_train_transforms(img_size=224, strong_aug=True)
    test_tf = get_test_transforms(img_size=224)

    train_loader = DataLoader(AdaptationDataset(adapt_train_df, train_tf), batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(AdaptationDataset(adapt_val_df, test_tf), batch_size=args.batch_size, shuffle=False)
    field_test_loader = DataLoader(AdaptationDataset(adapt_test_df, test_tf), batch_size=args.batch_size, shuffle=False)

    lab_test_csv = processed_path / "plantvillage_test.csv"
    lab_test_loader = None
    if lab_test_csv.exists():
        lab_test_loader = DataLoader(AdaptationDataset(pd.read_csv(lab_test_csv), test_tf), batch_size=32, shuffle=False)

    model = get_model(args.model, num_classes=num_classes, pretrained=False)
    if os.path.exists(args.base_checkpoint):
        ckpt = torch.load(args.base_checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"[OK] Da nap trong so tu mo hinh Lab ({args.base_checkpoint})")
    else:
        print(f"[CANH BAO] Khong tim thay {args.base_checkpoint}, su dung weights mac dinh.")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    _, initial_val_acc = evaluate_adaptation(model, val_loader, criterion, device)
    _, initial_field_acc = evaluate_adaptation(model, field_test_loader, criterion, device)
    initial_lab_acc = 0.0
    if lab_test_loader is not None:
        _, initial_lab_acc = evaluate_adaptation(model, lab_test_loader, criterion, device)
    print(
        f"[*] Truoc Adaptation -> Field Val: {initial_val_acc:.2f}% | "
        f"Field Test: {initial_field_acc:.2f}% | Lab Test: {initial_lab_acc:.2f}%"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    history = {
        "model": args.model,
        "experiment_mode": "domain_adaptation",
        "selection_criterion": "plantdoc_val_acc",
        "strong_aug": True,
        "epochs": args.epochs,
        "completed_epochs": 0,
        "seed": args.seed,
        "selected_epoch": 0,
        "best_epoch": 0,
        "selected_val_acc": 0.0,
        "selected_lab_acc": 0.0,
        "selected_field_acc": 0.0,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lab_acc": [],
        "field_acc": [],
    }
    best_val_acc = -1.0
    selected_epoch = 0
    selected_lab_acc = 0.0
    selected_field_acc = 0.0

    print("\n[*] Bat dau Supervised Domain Adaptation...")
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * images.size(0)
            correct += outputs.argmax(dim=1).eq(labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_loss = total_loss / max(total, 1)
        train_acc = (correct / max(total, 1)) * 100.0

        val_loss, val_acc = evaluate_adaptation(model, val_loader, criterion, device)
        _, field_acc = evaluate_adaptation(model, field_test_loader, criterion, device)
        lab_acc = 0.0
        if lab_test_loader is not None:
            _, lab_acc = evaluate_adaptation(model, lab_test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["field_acc"].append(field_acc)
        history["lab_acc"].append(lab_acc)
        history["completed_epochs"] = epoch

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | Train Loss: {train_loss:.4f} - Acc: {train_acc:.2f}% | "
            f"Field Val: {val_acc:.2f}% | Field Test: {field_acc:.2f}% | Lab Test: {lab_acc:.2f}%",
            flush=True
        )

        ckpt_args = vars(args).copy()
        ckpt_args["experiment_mode"] = "domain_adaptation"
        ckpt_args["strong_aug"] = True
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_acc": val_acc,
            "field_acc": field_acc,
            "lab_acc": lab_acc,
            "args": ckpt_args,
        }
        # Chon checkpoint DUY NHAT theo Field Val (`plantdoc_val.csv`)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            selected_epoch = epoch
            selected_lab_acc = lab_acc
            selected_field_acc = field_acc
            history["selected_epoch"] = epoch
            history["best_epoch"] = epoch
            history["selected_val_acc"] = val_acc
            history["selected_lab_acc"] = lab_acc
            history["selected_field_acc"] = field_acc
            torch.save(payload, save_path / "best_adaptation_model.pth")
        torch.save(payload, save_path / "last_model.pth")

    # Danh gia lai dung checkpoint duoc chon theo Validation
    best_ckpt = torch.load(save_path / "best_adaptation_model.pth", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, final_field_acc = evaluate_adaptation(model, field_test_loader, criterion, device)
    final_lab_acc = 0.0
    if lab_test_loader is not None:
        _, final_lab_acc = evaluate_adaptation(model, lab_test_loader, criterion, device)
    history["selected_field_acc"] = final_field_acc
    history["selected_lab_acc"] = final_lab_acc

    print("\n" + "=" * 70)
    print(f" HOÀN TẤT SUPERVISED DOMAIN ADAPTATION TRONG {(time.time() - t0)/60:.2f} PHÚT!")
    print(f" - Checkpoint được chọn theo plantdoc_val tại Epoch {selected_epoch} (Val Acc = {best_val_acc:.2f}%)")
    print(f" - Tại Epoch {selected_epoch}: Field Test = {final_field_acc:.2f}% (từ {initial_field_acc:.2f}%, +{final_field_acc - initial_field_acc:.2f}%) | Lab Test = {final_lab_acc:.2f}%")
    print(f" - Đã lưu checkpoint tại: {save_path.resolve()}")
    print("=" * 70)

    with open(save_path / "adaptation_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
