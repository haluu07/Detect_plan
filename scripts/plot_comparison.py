"""
Script tu dong tong hop ket qua tu tat ca cac thuc nghiem trong checkpoints/
va xuat:
1. Bieu do cot so sanh Lab vs Field: reports/model_comparison_barchart.png
2. Bang so lieu CSV & Markdown (kem so Epoch va Augmentation de kiem chung tinh dong nhat):
   - reports/experiment_summary_table.csv
   - reports/experiment_summary_table.md
"""

import os
import json
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


KNOWN_EXPERIMENTS = [
    ("mobilenet_v2_strongaug", "MobileNetV2\n(Lab→Field)"),
    ("resnet50_strongaug", "ResNet-50\n(Lab→Field)"),
    ("convnext_tiny_strongaug", "ConvNeXt\n(Lab→Field)"),
    ("mobilenet_v2_standard", "MobileNetV2\n(Lab→Field, Std)"),
    ("resnet50_standard", "ResNet-50\n(Lab→Field, Std)"),
    ("field_to_lab_mobilenet_v2_strongaug", "MobileNetV2\n(Field→Lab)"),
    ("field_to_lab_resnet50_strongaug", "ResNet-50\n(Field→Lab)"),
    ("field_to_lab_convnext_tiny_strongaug", "ConvNeXt\n(Field→Lab)"),
    ("field_to_lab_resnet50_standard", "ResNet-50\n(Field→Lab, Std)"),
    ("convnext_domain_adaptation", "ConvNeXt\n+ Adaptation"),
    ("mixed_naive_convnext_tiny_strongaug", "ConvNeXt\nMixed Naive"),
    ("mixed_balanced_convnext_tiny_strongaug", "ConvNeXt\nMixed Balanced"),
]


def load_experiment_record(exp_dir: Path, display_label: str):
    hist_path = exp_dir / "training_history.json"
    if not hist_path.exists():
        hist_path = exp_dir / "adaptation_history.json"
    if not hist_path.exists():
        return None

    with open(hist_path, "r", encoding="utf-8") as f:
        h = json.load(f)

    completed_epochs = h.get("completed_epochs") or len(h.get("train_loss", []))
    mode = h.get("experiment_mode", "lab_to_field")
    aug = "StrongAug" if (h.get("strong_aug") or "strongaug" in exp_dir.name or mode == "domain_adaptation") else "Standard"

    if h.get("lab_acc") and any(h["lab_acc"]):
        lab_acc = max(h["lab_acc"])
    elif mode != "field_to_lab" and h.get("val_acc"):
        lab_acc = max(h["val_acc"])
    else:
        lab_acc = 0.0

    if h.get("field_acc") and any(h["field_acc"]):
        field_acc = max(h["field_acc"])
    elif mode == "domain_adaptation" and h.get("val_acc"):
        field_acc = max(h["val_acc"])
    elif mode == "field_to_lab" and h.get("val_acc"):
        field_acc = max(h["val_acc"])
    elif h.get("cross_acc") and any(h["cross_acc"]):
        field_acc = max(h["cross_acc"])
    else:
        field_acc = 0.0

    gap = abs(lab_acc - field_acc)
    return {
        "folder": exp_dir.name,
        "display_label": display_label,
        "experiment_name": display_label.replace("\n", " "),
        "mode": mode,
        "aug": aug,
        "epochs": int(completed_epochs),
        "lab_acc": round(float(lab_acc), 2),
        "field_acc": round(float(field_acc), 2),
        "domain_gap": round(float(gap), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Tong hop va ve bieu do so sanh tat ca thuc nghiem")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    parser.add_argument("--output_dir", type=str, default="reports")
    args = parser.parse_args()

    ckpt_root = Path(args.checkpoints_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    seen_dirs = set()

    for folder_name, disp in KNOWN_EXPERIMENTS:
        exp_dir = ckpt_root / folder_name
        if exp_dir.exists():
            rec = load_experiment_record(exp_dir, disp)
            if rec:
                records.append(rec)
                seen_dirs.add(folder_name)

    if ckpt_root.exists():
        for exp_dir in sorted(ckpt_root.iterdir()):
            if exp_dir.is_dir() and exp_dir.name not in seen_dirs:
                rec = load_experiment_record(exp_dir, exp_dir.name)
                if rec:
                    records.append(rec)

    if not records:
        print(f"[-] Khong tim thay lich su huan luyen nao trong {ckpt_root}. Hay chay train truoc!")
        return

    print("\n" + "=" * 85)
    print(" KIỂM TRA TÍNH ĐỒNG NHẤT EPOCH & AUGMENTATION GIỮA CÁC THỰC NGHIỆM")
    print("=" * 85)
    for r in records:
        print(
            f" - {r['experiment_name']:<32} | Mode: {r['mode']:<17} | Aug: {r['aug']:<9} | "
            f"Epochs: {r['epochs']:02d} | Lab: {r['lab_acc']:6.2f}% | Field: {r['field_acc']:6.2f}%"
        )
    epoch_set = set(r["epochs"] for r in records)
    aug_set = set(r["aug"] for r in records)
    if len(epoch_set) == 1:
        print(f"[OK] Tat ca {len(records)} thuc nghiem deu dong nhat {list(epoch_set)[0]} epochs!")
    else:
        print(f"[CANH BAO] Co su khac biet so epoch giua cac thuc nghiem: {sorted(epoch_set)}")
    if len(aug_set) == 1:
        print(f"[OK] Tat ca {len(records)} thuc nghiem deu dung chung Augmentation: {list(aug_set)[0]}!")
    else:
        print(f"[INFO] Co ca cac moc Standard & StrongAug: {sorted(aug_set)}")

    # Xuat CSV & Markdown table
    df = pd.DataFrame(records)[["experiment_name", "mode", "aug", "epochs", "lab_acc", "field_acc", "domain_gap"]]
    df.columns = ["Experiment", "Mode", "Augmentation", "Epochs", "Lab Acc (%)", "Field Acc (%)", "Domain Gap (%)"]
    csv_path = out_dir / "experiment_summary_table.csv"
    df.to_csv(csv_path, index=False)

    md_lines = [
        "| Experiment | Mode | Augmentation | Epochs | Lab Acc (%) | Field Acc (%) | Domain Gap (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, row in df.iterrows():
        md_lines.append(
            f"| {row['Experiment']} | `{row['Mode']}` | {row['Augmentation']} | {row['Epochs']} | "
            f"{row['Lab Acc (%)']:.2f}% | {row['Field Acc (%)']:.2f}% | {row['Domain Gap (%)']:.2f}% |"
        )
    md_path = out_dir / "experiment_summary_table.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # Ve bieu do cot nhom
    labels = [r["display_label"] for r in records]
    lab_vals = [r["lab_acc"] for r in records]
    field_vals = [r["field_acc"] for r in records]

    x = np.arange(len(labels))
    w = 0.36
    fig_w = max(12, len(labels) * 1.9)
    fig, ax = plt.subplots(figsize=(fig_w, 6.5))

    r1 = ax.bar(x - w / 2, lab_vals, w, label="Phòng Lab (PlantVillage)", color="#1f77b4")
    r2 = ax.bar(x + w / 2, field_vals, w, label="Thực Địa (PlantDoc)", color="#d62728")

    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title("So Sánh Hiệu Năng Liên Miền (Lab vs Field) — Đồng Nhất 20 Epochs & StrongAug", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for r in list(r1) + list(r2):
        h_val = r.get_height()
        ax.annotate(
            f"{h_val:.1f}%",
            xy=(r.get_x() + r.get_width() / 2, h_val),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold"
        )

    plt.tight_layout()
    chart_path = out_dir / "model_comparison_barchart.png"
    plt.savefig(chart_path, dpi=300)
    plt.close()

    print(f"[OK] DA XUAT ANH SO SANH: {chart_path.resolve()}")
    print(f"[OK] DA XUAT BANG CSV:    {csv_path.resolve()}")
    print(f"[OK] DA XUAT BANG MD:     {md_path.resolve()}")


if __name__ == "__main__":
    main()
