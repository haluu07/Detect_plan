"""
Script danh gia toan dien mo hinh da huan luyen tren ca 3 tap chuan hoa:
1. Lab Test (PlantVillage 38 classes)
2. Lab Test Shared (PlantVillage cac lop giao nhau voi PlantDoc - cong bang cho Field -> Lab)
3. Field Test (PlantDoc unseen test set)

Xuat:
- Confusion Matrix cho tung tap
- Per-class classification report (CSV)
- evaluation_summary.json gom day du thong tin mode, epoch va do tut giam (Domain Gap)
"""

import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except ImportError:
    sns = None
import torch
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from tqdm import tqdm

from dataset import build_dataloaders
from models import get_model


def run_inference(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for images, labels, paths in tqdm(dataloader, desc="Inference", leave=False):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            all_paths.extend(paths)

    return np.array(all_preds), np.array(all_labels), all_paths


def plot_and_save_cm(y_true, y_pred, class_names, output_file: Path, title: str):
    unique_labels = sorted(list(set(y_true) | set(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    sub_class_names = [class_names[i] for i in unique_labels]

    plt.figure(figsize=(14, 12))
    if sns is not None:
        sns.heatmap(
            cm, annot=False, fmt="d", cmap="Blues",
            xticklabels=sub_class_names, yticklabels=sub_class_names
        )
    else:
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar()
        tick_marks = np.arange(len(sub_class_names))
        plt.xticks(tick_marks, sub_class_names)
        plt.yticks(tick_marks, sub_class_names)
    plt.title(title, fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[SAVED] Da luu bieu do ma tran nham lan tai: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Danh gia Cross-Domain Generalization (Da che do)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Duong dan toi file .pth checkpoint")
    parser.add_argument("--model", type=str, default=None, help="Kien truc model (mac dinh doc tu checkpoint)")
    parser.add_argument("--experiment_mode", type=str, default=None,
                        choices=["lab_to_field", "field_to_lab", "mixed_naive", "mixed_balanced", "domain_adaptation"],
                        help="Che do thuc nghiem (tu dong doc tu checkpoint neu bo trong)")
    parser.add_argument("--processed_dir", type=str, default="data/processed")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="reports")
    parser.add_argument("--eval_name", type=str, default=None, help="Ten thu muc bao cao tuy chon")
    parser.add_argument("--gpu_id", type=int, default=0, help="ID cua GPU")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = torch.device(f"cuda:{args.gpu_id}")
        gpu_info = f"{device} ({torch.cuda.get_device_name(args.gpu_id)})"
    else:
        device = torch.device("cpu")
        gpu_info = "CPU"

    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}

    model_name = args.model or ckpt_args.get("model", "resnet50")
    exp_mode = args.experiment_mode or ckpt_args.get("experiment_mode", "lab_to_field")
    ckpt_epoch = ckpt.get("epoch", None) if isinstance(ckpt, dict) else None
    epochs_trained = ckpt_args.get("epochs", None)

    print("\n" + "=" * 70)
    print(" ĐÁNH GIÁ TỔNG QUÁT HÓA LIÊN MIỀN (CROSS-DOMAIN EVALUATION)")
    print(f" Checkpoint: {args.checkpoint} (Epoch {ckpt_epoch}/{epochs_trained})")
    print(f" Model: {model_name} | Mode: {exp_mode} | Device: {gpu_info}")
    print("=" * 70)

    classes_json = Path(args.processed_dir) / "classes.json"
    with open(classes_json, "r", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    num_classes = len(classes)

    model = get_model(model_name, num_classes=num_classes, pretrained=False)
    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    loader_mode = "lab_to_field" if exp_mode == "domain_adaptation" else exp_mode
    loaders = build_dataloaders(
        processed_dir=args.processed_dir,
        batch_size=args.batch_size,
        experiment_mode=loader_mode,
    )

    folder_tag = args.eval_name or f"{ckpt_path.parent.name}_{ckpt_path.stem}"
    out_dir = Path(args.output_dir) / folder_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "model": model_name,
        "experiment_mode": exp_mode,
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": ckpt_epoch,
        "epochs_trained": epochs_trained,
    }

    # 1. Lab Test (All 38 classes)
    if "test_lab" in loaders:
        print("\n[1/3] Dang danh gia tren PlantVillage Lab Test (38 lop)...")
        y_pred_lab, y_true_lab, _ = run_inference(model, loaders["test_lab"], device)
        acc_lab = accuracy_score(y_true_lab, y_pred_lab) * 100
        f1_lab = f1_score(y_true_lab, y_pred_lab, average="macro") * 100
        summary["lab_acc_all38"] = round(acc_lab, 2)
        summary["lab_f1_all38"] = round(f1_lab, 2)
        print(f"  -> Lab Test (38 classes): Acc = {acc_lab:.2f}% | Macro-F1 = {f1_lab:.2f}%")
        plot_and_save_cm(
            y_true_lab, y_pred_lab, classes, out_dir / "confusion_matrix_lab_all38.png",
            f"Lab Test (38 classes) - {model_name} [{exp_mode}]"
        )

    # 2. Lab Test Shared Classes (Cong bang cho Field -> Lab)
    if "test_lab_shared" in loaders:
        print("\n[2/3] Dang danh gia tren PlantVillage Lab Test (Shared Classes)...")
        y_pred_sh, y_true_sh, _ = run_inference(model, loaders["test_lab_shared"], device)
        acc_sh = accuracy_score(y_true_sh, y_pred_sh) * 100
        f1_sh = f1_score(y_true_sh, y_pred_sh, average="macro") * 100
        summary["lab_acc_shared"] = round(acc_sh, 2)
        summary["lab_f1_shared"] = round(f1_sh, 2)
        print(f"  -> Lab Test (Shared):     Acc = {acc_sh:.2f}% | Macro-F1 = {f1_sh:.2f}%")
        plot_and_save_cm(
            y_true_sh, y_pred_sh, classes, out_dir / "confusion_matrix_lab_shared.png",
            f"Lab Test (Shared Classes) - {model_name} [{exp_mode}]"
        )

    # 3. Field Test (PlantDoc Unseen Test)
    if "test_field" in loaders:
        print("\n[3/3] Dang danh gia tren PlantDoc Field Test...")
        y_pred_fld, y_true_fld, _ = run_inference(model, loaders["test_field"], device)
        acc_fld = accuracy_score(y_true_fld, y_pred_fld) * 100
        f1_fld = f1_score(y_true_fld, y_pred_fld, average="macro") * 100
        summary["field_acc"] = round(acc_fld, 2)
        summary["field_f1"] = round(f1_fld, 2)
        print(f"  -> Field Test (PlantDoc): Acc = {acc_fld:.2f}% | Macro-F1 = {f1_fld:.2f}%")
        plot_and_save_cm(
            y_true_fld, y_pred_fld, classes, out_dir / "confusion_matrix_field.png",
            f"Field Test (PlantDoc) - {model_name} [{exp_mode}]"
        )

        unique_labels = sorted(list(set(y_true_fld)))
        target_names = [classes[i] for i in unique_labels]
        report = classification_report(
            y_true_fld, y_pred_fld, labels=unique_labels, target_names=target_names,
            output_dict=True, zero_division=0
        )
        pd.DataFrame(report).transpose().to_csv(out_dir / "field_classification_report.csv")

    # Tinh Performance Gap theo tung chieu
    if exp_mode == "field_to_lab" and "field_acc" in summary and "lab_acc_shared" in summary:
        drop = summary["field_acc"] - summary["lab_acc_shared"]
        summary["indomain_acc"] = summary["field_acc"]
        summary["crossdomain_acc"] = summary["lab_acc_shared"]
        summary["performance_drop"] = round(drop, 2)
        print("\n" + "=" * 60)
        print(" TỔNG KẾT CHIỀU NGƯỢC (FIELD -> LAB):")
        print(f" * In-Domain Field (PlantDoc):           {summary['field_acc']}%")
        print(f" * Cross-Domain Lab (Shared Classes):    {summary['lab_acc_shared']}%")
        print(f" * Mức chênh lệch (Field - Lab Shared):  -{drop:.2f}%")
        print("=" * 60)
    elif "lab_acc_all38" in summary and "field_acc" in summary:
        drop = summary["lab_acc_all38"] - summary["field_acc"]
        summary["indomain_acc"] = summary["lab_acc_all38"]
        summary["crossdomain_acc"] = summary["field_acc"]
        summary["performance_drop"] = round(drop, 2)
        print("\n" + "=" * 60)
        print(f" TỔNG KẾT HIỆU NĂNG ({exp_mode.upper()}):")
        print(f" * Lab Test (PlantVillage 38 lop): {summary['lab_acc_all38']}%")
        print(f" * Field Test (PlantDoc):          {summary['field_acc']}%")
        print(f" * Khoảng cách Lab - Field:        {drop:.2f}%")
        print("=" * 60)

    with open(out_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[HOÀN TẤT] Bao cao da duoc luu tai: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
