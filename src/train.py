"""
Pipeline Huan luyen Deep Learning dong nhat 20 epochs ho tro GPU/CUDA, AMP, Cosine Annealing,
va nhieu che do thuc nghiem:
- lab_to_field: Train PlantVillage (Lab) -> Test PlantDoc (Field)
- field_to_lab: Train PlantDoc (Field) -> Test PlantVillage Shared (Lab)
- mixed_naive: Tron Lab + Field giu nguyen ty le goc
- mixed_balanced: Tron Lab + Field co WeightedRandomSampler can bang ty le mien

Luu y khoa hoc:
- Checkpoint tot nhat (`best_indomain_model.pth` / `best_model.pth`) CHI duoc chon dua tren tap Validation (`val_acc`),
  tuyet doi khong nhin tap Test de chon model (tranh Test Set Leakage).
- Ket qua Lab Test va Field Test duoc bao cao tai CUNG mot epoch duoc chon (`selected_epoch`).
"""

import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from dataset import build_dataloaders
from models import get_model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    """
    Early stopping giup dung huan luyen som khi metric theo doi khong cai thien sau `patience` epoch.
    Mac dinh tat (patience=0) de dam bao tat ca mo hinh chay dong nhat 20 epochs.
    """
    def __init__(self, patience=5, min_delta=1e-4, mode="max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, current_val):
        score = current_val
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == "max":
            if score < self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        elif self.mode == "min":
            if score > self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = score
                self.counter = 0
        return self.early_stop


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels, _ in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast(enabled=torch.cuda.is_available()):
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / max(total, 1)
    acc = (correct / max(total, 1)) * 100.0
    return avg_loss, acc


def train_epoch(model, train_loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels, _ in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=torch.cuda.is_available()):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{(correct/max(total,1))*100:.2f}%"})

    return total_loss / max(total, 1), (correct / max(total, 1)) * 100.0


def resolve_save_dir(args) -> Path:
    if args.exp_name:
        return Path(args.save_dir) / args.exp_name
    aug_tag = "strongaug" if args.strong_aug else "standard"
    if args.experiment_mode == "lab_to_field":
        return Path(args.save_dir) / f"{args.model}_{aug_tag}"
    return Path(args.save_dir) / f"{args.experiment_mode}_{args.model}_{aug_tag}"


def main():
    parser = argparse.ArgumentParser(description="Deep Learning Training Pipeline (Unified 20 Epochs)")
    parser.add_argument("--model", type=str, default="resnet50",
                        choices=["resnet50", "mobilenet_v2", "convnext_tiny", "swin_tiny", "efficientnet_b0"],
                        help="Kien truc mo hinh")
    parser.add_argument("--experiment_mode", type=str, default="lab_to_field",
                        choices=["lab_to_field", "field_to_lab", "mixed_naive", "mixed_balanced"],
                        help="Che do thuc nghiem (lab_to_field, field_to_lab, mixed_naive, mixed_balanced)")
    parser.add_argument("--field_ratio", type=float, default=0.5,
                        help="Ty le lay mau tap Field trong moi batch cho mixed_balanced (mac dinh: 0.5)")
    parser.add_argument("--shared_classes_only", action="store_true",
                        help="Chi train tren cac lop giao nhau giua Lab va Field")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Ten thu muc luu checkpoint tuy chon")
    parser.add_argument("--epochs", type=int, default=20,
                        help="So epoch huan luyen dong nhat (mac dinh: 20)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size (mac dinh: 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate khoi dau")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Weight decay")
    parser.add_argument("--seed", type=int, default=42, help="Random seed co dinh de tai lap ket qua")
    parser.add_argument("--strong_aug", action="store_true",
                        help="Bat Strong Augmentation (RandAugment, ColorJitter)")
    parser.add_argument("--num_workers", type=int, default=4, help="So workers dataloader")
    parser.add_argument("--processed_dir", type=str, default="data/processed")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--patience", type=int, default=0,
                        help="Early Stopping patience (mac dinh: 0 = TAT de dong nhat 20 epochs)")
    parser.add_argument("--early_stop_metric", type=str, default="val_loss", choices=["val_loss", "val_acc"],
                        help="Metric theo doi cho Early Stopping")
    parser.add_argument("--force_gpu", action="store_true", default=True,
                        help="Ep buoc train bang GPU (mac dinh: True)")
    parser.add_argument("--no_force_gpu", dest="force_gpu", action="store_false",
                        help="Cho phep chay bang CPU neu khong tim thay GPU")
    parser.add_argument("--gpu_id", type=int, default=0, help="ID cua GPU")
    args = parser.parse_args()

    set_seed(args.seed)

    if not torch.cuda.is_available():
        if args.force_gpu:
            raise RuntimeError(
                "\n" + "!" * 75 + "\n"
                "[LỖI: KHÔNG TÌM THẤY GPU CUDA!]\n"
                "Chế độ ép buộc GPU (--force_gpu) đang BẬT.\n"
                "(*) Nếu muốn chạy thử nghiệm trên CPU, hãy thêm cờ: --no_force_gpu\n"
                + "!" * 75
            )
        device = torch.device("cpu")
        print("\n[CẢNH BÁO] Đang chạy trên CPU (tốc độ sẽ rất chậm!).")
    else:
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f"cuda:{args.gpu_id}")
        torch.backends.cudnn.benchmark = True
        gpu_name = torch.cuda.get_device_name(args.gpu_id)
        total_vram = torch.cuda.get_device_properties(args.gpu_id).total_memory / (1024 ** 3)
        print("\n" + "=" * 70)
        print(" [GPU ACCELERATION ĐÃ KÍCH HOẠT]")
        print(f" * Thiết bị: GPU {args.gpu_id} - {gpu_name} ({total_vram:.2f} GB VRAM)")
        print("=" * 70)

    print("\n" + "=" * 70)
    print(f" HUẤN LUYỆN MÔ HÌNH: {args.model.upper()} | MODE: {args.experiment_mode.upper()}")
    print(f" Thiết bị: {device} | Batch Size: {args.batch_size} | Epochs: {args.epochs} | Seed: {args.seed}")
    print(f" Augmentation: {'STRONG (Domain Generalization)' if args.strong_aug else 'STANDARD BASELINE'}")
    print(" Model Selection: Validation-only (val_acc) — Khong dung tap Test de chon checkpoint")
    print("=" * 70)

    loaders = build_dataloaders(
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        strong_aug=args.strong_aug,
        experiment_mode=args.experiment_mode,
        shared_classes_only=args.shared_classes_only,
        field_ratio=args.field_ratio,
        seed=args.seed,
    )

    if "train" not in loaders or "val" not in loaders:
        print("[-] Khong tim thay tap train/val trong data/processed. Hay chay `python scripts/prepare_datasets.py` truoc!")
        return

    classes_json = Path(args.processed_dir) / "classes.json"
    with open(classes_json, "r", encoding="utf-8") as f:
        classes_data = json.load(f)
    num_classes = classes_data["num_classes"]
    print(f"[+] So luong lop phan loai (output head): {num_classes}")

    model = get_model(args.model, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    save_dir = resolve_save_dir(args)
    save_dir.mkdir(parents=True, exist_ok=True)

    early_stopper = None
    if args.patience > 0:
        early_mode = "min" if args.early_stop_metric == "val_loss" else "max"
        early_stopper = EarlyStopping(patience=args.patience, min_delta=1e-4, mode=early_mode)
        print(f"[+] Bat Early Stopping: '{args.early_stop_metric}' | Patience = {args.patience}")
    else:
        print(f"[+] Early Stopping: TAT (Chay dong nhat du {args.epochs} epochs)")

    lab_eval_loader = (
        loaders.get("test_lab_shared")
        if (args.experiment_mode == "field_to_lab" or args.shared_classes_only) and "test_lab_shared" in loaders
        else loaders.get("test_lab")
    )
    field_eval_loader = loaders.get("test_field")

    best_val_acc = -1.0
    best_indomain_epoch = 0
    selected_lab_acc = 0.0
    selected_field_acc = 0.0

    history = {
        "model": args.model,
        "experiment_mode": args.experiment_mode,
        "selection_criterion": "val_acc",
        "epochs": args.epochs,
        "completed_epochs": 0,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "strong_aug": args.strong_aug,
        "field_ratio": args.field_ratio if args.experiment_mode == "mixed_balanced" else None,
        "shared_classes_only": args.shared_classes_only,
        "patience": args.patience,
        "selected_epoch": 0,
        "best_indomain_epoch": 0,
        "selected_val_acc": 0.0,
        "selected_lab_acc": 0.0,
        "selected_field_acc": 0.0,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "cross_acc": [],
        "lab_acc": [],
        "field_acc": [],
    }

    print("\n[*] Bat dau huan luyen...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch(model, loaders["train"], criterion, optimizer, scaler, device)
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device)
        scheduler.step()

        lab_acc = 0.0
        if lab_eval_loader is not None:
            _, lab_acc = evaluate(model, lab_eval_loader, criterion, device)

        field_acc = 0.0
        if field_eval_loader is not None:
            _, field_acc = evaluate(model, field_eval_loader, criterion, device)

        cross_acc = lab_acc if args.experiment_mode == "field_to_lab" else field_acc

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["cross_acc"].append(cross_acc)
        history["lab_acc"].append(lab_acc)
        history["field_acc"].append(field_acc)
        history["completed_epochs"] = epoch

        time_epoch = time.time() - epoch_start
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({time_epoch:.1f}s) | "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}% | Lab Test: {lab_acc:.2f}% | Field Test: {field_acc:.2f}%"
        )

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_acc": val_acc,
            "cross_acc": cross_acc,
            "lab_acc": lab_acc,
            "field_acc": field_acc,
            "args": vars(args),
        }

        # Chon va luu checkpoint DUY NHAT theo tap Validation (khong nhin Test set)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_indomain_epoch = epoch
            selected_lab_acc = lab_acc
            selected_field_acc = field_acc
            history["selected_epoch"] = epoch
            history["best_indomain_epoch"] = epoch
            history["selected_val_acc"] = val_acc
            history["selected_lab_acc"] = lab_acc
            history["selected_field_acc"] = field_acc
            torch.save(ckpt_payload, save_dir / "best_indomain_model.pth")
            torch.save(ckpt_payload, save_dir / "best_model.pth")

        torch.save(ckpt_payload, save_dir / "last_model.pth")

        if early_stopper:
            metric_val = val_loss if args.early_stop_metric == "val_loss" else val_acc
            if early_stopper(metric_val):
                print(f"\n[EARLY STOPPING] Dung tai epoch {epoch:02d}.")
                break

    total_time = (time.time() - start_time) / 60.0
    print("\n" + "=" * 70)
    print(f" HUẤN LUYỆN HOÀN TẤT ({total_time:.2f} phút | {history['completed_epochs']} epochs)!")
    print(f" - Checkpoint được chọn theo Validation tại Epoch {best_indomain_epoch} (Val Acc = {best_val_acc:.2f}%)")
    print(f" - Tại cùng Epoch {best_indomain_epoch}: Lab Test = {selected_lab_acc:.2f}% | Field Test = {selected_field_acc:.2f}%")
    print(f" - Lưu checkpoints tại: {save_dir.resolve()}")
    print("=" * 70)

    with open(save_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
