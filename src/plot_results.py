"""
Script ve do thi truc quan hoa:
1. Do thi Learning Curves don le cho tung mo hinh & che do (Lab->Field, Field->Lab, Mixed, Adaptation)
   voi truc Epoch dong nhat 1..20.
2. Do thi Overlay so sanh truc tiep cac mo hinh tren cung truc 20 Epochs (--multi_compare).
"""

import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


MODE_LABELS = {
    "lab_to_field": "Train Lab -> Test Field",
    "field_to_lab": "Train Field -> Test Lab (Reverse)",
    "mixed_naive": "Mixed-Domain (Naive)",
    "mixed_balanced": "Mixed-Domain (Balanced Sampler)",
    "domain_adaptation": "Supervised Domain Adaptation (Fine-tuning)",
}


def plot_learning_curves(history_file: Path, output_file: Path, model_name: str = None):
    """Ve do thi Loss va Accuracy cho bat ky che do thuc nghiem nao"""
    with open(history_file, "r", encoding="utf-8") as f:
        h = json.load(f)

    n_epochs = len(h["train_loss"])
    epochs = list(range(1, n_epochs + 1))
    mode = h.get("experiment_mode", "lab_to_field")
    display_name = model_name or f"{h.get('model', 'Model')} [{MODE_LABELS.get(mode, mode)}]"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Loss Curves
    ax1.plot(epochs, h["train_loss"], "b-o", label="Train Loss", linewidth=2, markersize=4)
    if "val_loss" in h and h["val_loss"]:
        ax1.plot(epochs, h["val_loss"], "g-s", label="Validation Loss", linewidth=2, markersize=4)
    ax1.set_title(f"Hàm Mất Mát (Loss) - {display_name}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross Entropy Loss", fontsize=11)
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=9)

    # 2. Accuracy Curves (Lab vs Field)
    ax2.plot(epochs, h["train_acc"], "b--o", label="Train Acc", linewidth=1.8, markersize=3.5, alpha=0.8)
    if "val_acc" in h and h["val_acc"]:
        ax2.plot(epochs, h["val_acc"], "g-s", label="Val Acc", linewidth=1.8, markersize=4, alpha=0.85)

    if "lab_acc" in h and any(h["lab_acc"]):
        ax2.plot(epochs, h["lab_acc"], color="#1f77b4", marker="D", linewidth=2.2, markersize=5,
                 label="Lab Test Acc (PlantVillage)")
    if "field_acc" in h and any(h["field_acc"]):
        ax2.plot(epochs, h["field_acc"], color="#d62728", marker="^", linewidth=2.4, markersize=5.5,
                 label="Field Test Acc (PlantDoc)")
    elif "cross_acc" in h and any(h["cross_acc"]):
        ax2.plot(epochs, h["cross_acc"], color="#d62728", marker="^", linewidth=2.4, markersize=5.5,
                 label="Cross-Domain Acc")

    ax2.set_title(f"Độ Chính Xác Qua {n_epochs} Epochs - {display_name}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.set_xticks(epochs)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[SAVED] Da luu bieu do Learning Curves tai: {output_file}")


def plot_multi_compare(checkpoints_dir: Path, output_file: Path, history_files: list = None):
    """Ve bieu do chong nhieu mo hinh tren cung truc 20 Epochs (Lab Test vs Field Test)"""
    if history_files:
        paths = [Path(p) for p in history_files if Path(p).exists()]
    else:
        paths = sorted(list(checkpoints_dir.glob("*/*_history.json")))

    if not paths:
        print(f"[-] Khong tim thay file history nao trong {checkpoints_dir}")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    max_ep = 1

    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            h = json.load(f)
        n_ep = len(h.get("train_loss", []))
        if n_ep == 0:
            continue
        max_ep = max(max_ep, n_ep)
        ep = list(range(1, n_ep + 1))
        label = p.parent.name

        lab_curve = h.get("lab_acc") if any(h.get("lab_acc", [])) else h.get("val_acc", [])
        field_curve = h.get("field_acc") if any(h.get("field_acc", [])) else h.get("cross_acc", [])

        if lab_curve and any(lab_curve):
            ax1.plot(ep, lab_curve, marker="o", markersize=3.5, linewidth=2, label=f"{label} ({n_ep}ep)")
        if field_curve and any(field_curve):
            ax2.plot(ep, field_curve, marker="^", markersize=4, linewidth=2, label=f"{label} ({n_ep}ep)")

    ticks = list(range(1, max_ep + 1))
    ax1.set_title("PlantVillage (Lab) Accuracy Across Epochs", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(ticks)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8, loc="lower right")

    ax2.set_title("PlantDoc (Field) Accuracy Across Epochs", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(ticks)
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8, loc="lower right")

    plt.suptitle("So Sánh Hội Tụ Đồng Nhất Số Epoch Giữa Các Mô Hình & Chiến Lược", fontsize=13, fontweight="bold")
    plt.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=300)
    plt.close()
    print(f"[SAVED] Da luu bieu do Unified Epoch Curves tai: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ve bieu do Learning Curves & Multi-Experiment Overlay")
    parser.add_argument("--history", type=str, default="checkpoints/resnet50_standard/training_history.json")
    parser.add_argument("--output", type=str, default="reports/resnet50_learning_curves.png")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--multi_compare", action="store_true", help="Ve overlay nhieu thuc nghiem tren cung truc epoch")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    parser.add_argument("--histories", nargs="*", default=None)
    args = parser.parse_args()

    if args.multi_compare:
        out = Path(args.output)
        if args.output == "reports/resnet50_learning_curves.png":
            out = Path("reports/unified_20epoch_curves.png")
        plot_multi_compare(Path(args.checkpoints_dir), out, history_files=args.histories)
    else:
        plot_learning_curves(Path(args.history), Path(args.output), args.model)
