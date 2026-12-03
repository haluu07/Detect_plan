"""
Stage 1 Training Script: Huan luyen YOLO 1-class ('leaf') de phat hien vi tri tat ca cac la/cay trong anh thuc dia.
Su dung bo du lieu da chuan bi boi scripts/prepare_detection_dataset.py (data/plantdoc_det_yolo/data.yaml).
"""

import os
import json
import shutil
import argparse
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser(description="Train YOLO 1-class Leaf Detector (Stage 1)")
    parser.add_argument("--data_yaml", type=str, default="data/plantdoc_det_yolo/data.yaml")
    parser.add_argument("--yolo_model", type=str, default="yolov8n.pt", help="Base YOLO weights (vd: yolov8n.pt, yolo11n.pt)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=0, help="Early stopping patience (0 = tat)")
    parser.add_argument("--save_dir", type=str, default="checkpoints/leaf_detector_yolo")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("Chua cai dat ultralytics! Hay chay: pip install ultralytics>=8.2.0") from e

    data_yaml = Path(args.data_yaml)
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Khong tim thay {data_yaml}. Hay chay `python scripts/prepare_detection_dataset.py` truoc!"
        )

    device = args.gpu_id if torch.cuda.is_available() else "cpu"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print(" STAGE 1: HUẤN LUYỆN YOLO LEAF DETECTOR (1 CLASS: LEAF)")
    print(f" Model: {args.yolo_model} | Data: {data_yaml} | Epochs: {args.epochs} | Device: {device}")
    print("=" * 70)

    model = YOLO(args.yolo_model)
    train_results = model.train(
        data=str(data_yaml.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        seed=args.seed,
        patience=args.patience,
        project=str(save_dir.parent.resolve()),
        name=f"{save_dir.name}_runs",
        exist_ok=True,
    )

    run_dir = Path(getattr(train_results, "save_dir", save_dir.parent / f"{save_dir.name}_runs"))
    best_src = run_dir / "weights" / "best.pt"
    if not best_src.exists():
        best_src = run_dir / "weights" / "last.pt"

    best_dst = save_dir / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"[OK] Da sao chep trong so detector tot nhat toi: {best_dst.resolve()}")

    # Danh gia tren tap test neu co
    eval_model = YOLO(str(best_dst if best_dst.exists() else args.yolo_model))
    val_metrics = eval_model.val(
        data=str(data_yaml.resolve()),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        verbose=False,
    )

    box_metrics = getattr(val_metrics, "box", None)
    metrics_out = {
        "yolo_model": args.yolo_model,
        "epochs": args.epochs,
        "seed": args.seed,
        "imgsz": args.imgsz,
        "mAP50": round(float(getattr(box_metrics, "map50", 0.0)), 4) if box_metrics is not None else 0.0,
        "mAP50_95": round(float(getattr(box_metrics, "map", 0.0)), 4) if box_metrics is not None else 0.0,
        "precision": round(float(getattr(box_metrics, "mp", 0.0)), 4) if box_metrics is not None else 0.0,
        "recall": round(float(getattr(box_metrics, "mr", 0.0)), 4) if box_metrics is not None else 0.0,
        "weights_path": str(best_dst.resolve()),
    }

    metrics_file = save_dir / "detector_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(" KẾT QUẢ STAGE 1 LEAF DETECTOR TRÊN TẬP TEST:")
    print(f" - mAP@0.5:    {metrics_out['mAP50'] * 100:.2f}%")
    print(f" - mAP@0.5:95: {metrics_out['mAP50_95'] * 100:.2f}%")
    print(f" - Precision:  {metrics_out['precision'] * 100:.2f}%")
    print(f" - Recall:     {metrics_out['recall'] * 100:.2f}%")
    print(f" - Metrics JSON: {metrics_file.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
