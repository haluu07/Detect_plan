"""
He thong 2-Stage Multi-Leaf Disease Detection:
  Stage 1: YOLO Leaf Detector phat hien tung la/cay trong anh (ke ca anh co ca cay benh va cay khoe)
  Stage 2: ConvNeXt-Tiny Classifier + Binary Disease Aggregation phan loai tung crop thanh BENH (Do) hoac KHOE (Xanh)

Ho tro:
1. Import truc tiep class `TwoStagePlantDetector` vao FastAPI (`deploy/app_api.py`)
2. `--mask_to_shared`: Gioi han dau ra Stage 2 trong 27 lop giao nhau (`shared_classes.json`)
   de tranh du doan nham sang 11 lop chi co trong phong Lab (vd: Corn_(maize)___healthy).
3. `--image`: Chan doan 1 anh
4. `--demo_grid`: Tao luoi anh minh hoa tren tap PlantDoc Detection Test
5. `--mixed_health_demo`: Tao & danh gia luoi anh ghep thuc te co CA cay benh lan cay khoe trong cung khung hinh
6. `--evaluate`: Danh gia dinh luong tren tap PlantDoc Detection Test (`test_annotations.csv`)
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except ImportError:
    sns = None
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from models import get_model
from dataset import get_test_transforms


def compute_iou(box_a, box_b) -> float:
    """Tinh IoU giua 2 bbox [x1, y1, x2, y2]"""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / max(union, 1e-6)


class TwoStagePlantDetector:
    """
    Pipeline 2 giai doan:
    - Stage 1: YOLO 1-class ('leaf') xac dinh toa do cac la/cay trong anh
    - Stage 2: ConvNeXt-Tiny phan loai benh/khoe tung la voi Binary Disease Aggregation
    """
    def __init__(
        self,
        yolo_weights: str,
        classifier_checkpoint: str,
        classes_json: str,
        model_name: str = "convnext_tiny",
        device=None,
        det_conf: float = 0.25,
        det_iou: float = 0.45,
        pad_ratio: float = 0.08,
        disease_threshold: float = 0.35,
        shared_classes_json: str = None,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("Thieu thu vien ultralytics. Hay chay: pip install ultralytics>=8.2.0") from e

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.det_conf = det_conf
        self.det_iou = det_iou
        self.pad_ratio = pad_ratio
        self.disease_threshold = disease_threshold

        with open(classes_json, "r", encoding="utf-8") as f:
            self.classes = json.load(f)["classes"]

        self.disallowed_indices = []
        allowed_set = set(range(len(self.classes)))
        if shared_classes_json and os.path.exists(shared_classes_json):
            with open(shared_classes_json, "r", encoding="utf-8") as f:
                shared_indices = json.load(f).get("shared_label_indices", [])
            if shared_indices:
                allowed_set = set(int(i) for i in shared_indices)
                self.disallowed_indices = [i for i in range(len(self.classes)) if i not in allowed_set]

        self.healthy_indices = [i for i, c in enumerate(self.classes) if i in allowed_set and "healthy" in c.lower()]
        self.disease_indices = [i for i, c in enumerate(self.classes) if i in allowed_set and "healthy" not in c.lower()]

        self.yolo = YOLO(str(yolo_weights))
        self.classifier = get_model(model_name, num_classes=len(self.classes), pretrained=False)
        ckpt = torch.load(classifier_checkpoint, map_location=self.device)
        state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        self.classifier.load_state_dict(state_dict)
        self.classifier.to(self.device)
        self.classifier.eval()

        self.transform = get_test_transforms(img_size=224)

    def _classify_crops(self, crops: list):
        if not crops:
            return []
        batch_tensor = torch.stack([self.transform(c) for c in crops]).to(self.device)
        with torch.no_grad():
            logits = self.classifier(batch_tensor)
            if self.disallowed_indices:
                logits[:, self.disallowed_indices] = -1e9
            probs_batch = F.softmax(logits, dim=1)

        results = []
        for probs in probs_batch:
            prob_healthy_total = float(probs[self.healthy_indices].sum().item()) if self.healthy_indices else 0.0
            prob_disease_total = float(probs[self.disease_indices].sum().item()) if self.disease_indices else 0.0

            top_prob, top_idx = torch.topk(probs, k=min(3, len(self.classes)))
            raw_top1_class = self.classes[top_idx[0].item()]
            raw_top1_conf = round(float(top_prob[0].item()) * 100.0, 2)

            if self.disease_indices:
                dis_probs = probs[self.disease_indices]
                best_dis_orig_idx = self.disease_indices[int(torch.argmax(dis_probs).item())]
                best_dis_class = self.classes[best_dis_orig_idx]
            else:
                best_dis_class = raw_top1_class

            if prob_disease_total >= self.disease_threshold:
                is_healthy = False
                if "healthy" in raw_top1_class.lower():
                    chosen_class = best_dis_class
                    chosen_conf = round(prob_disease_total * 100.0, 2)
                else:
                    chosen_class = raw_top1_class
                    chosen_conf = raw_top1_conf
            else:
                chosen_class = raw_top1_class
                chosen_conf = raw_top1_conf
                is_healthy = ("healthy" in chosen_class.lower())

            top3 = [
                {
                    "class_raw": self.classes[idx.item()],
                    "confidence_percent": round(float(p.item()) * 100.0, 2),
                }
                for p, idx in zip(top_prob, top_idx)
            ]

            results.append({
                "class_code": chosen_class,
                "is_healthy": is_healthy,
                "cls_conf": chosen_conf,
                "disease_prob_total": round(prob_disease_total * 100.0, 2),
                "healthy_prob_total": round(prob_healthy_total * 100.0, 2),
                "top3": top3,
            })
        return results

    def predict_image(self, img_pil: Image.Image) -> dict:
        img_rgb = img_pil.convert("RGB")
        w, h = img_rgb.size

        yolo_res = self.yolo.predict(
            source=img_rgb,
            conf=self.det_conf,
            iou=self.det_iou,
            verbose=False,
        )

        boxes_xyxy = []
        det_confs = []
        if len(yolo_res) > 0 and yolo_res[0].boxes is not None and len(yolo_res[0].boxes) > 0:
            boxes_xyxy = yolo_res[0].boxes.xyxy.cpu().numpy().tolist()
            det_confs = yolo_res[0].boxes.conf.cpu().numpy().tolist()

        fallback_whole = False
        if len(boxes_xyxy) == 0:
            fallback_whole = True
            boxes_xyxy = [[0.0, 0.0, float(w), float(h)]]
            det_confs = [1.0]

        crops = []
        clean_boxes = []
        clean_confs = []
        for box, conf in zip(boxes_xyxy, det_confs):
            x1, y1, x2, y2 = box
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            px = bw * self.pad_ratio
            py = bh * self.pad_ratio
            cx1 = max(0, int(round(x1 - px)))
            cy1 = max(0, int(round(y1 - py)))
            cx2 = min(w, int(round(x2 + px)))
            cy2 = min(h, int(round(y2 + py)))
            if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                continue
            crops.append(img_rgb.crop((cx1, cy1, cx2, cy2)))
            clean_boxes.append([int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))])
            clean_confs.append(round(float(conf) * 100.0, 2))

        if not crops:
            fallback_whole = True
            crops = [img_rgb]
            clean_boxes = [[0, 0, w, h]]
            clean_confs = [100.0]

        cls_outputs = self._classify_crops(crops)

        detections = []
        for bbox, d_conf, c_out in zip(clean_boxes, clean_confs, cls_outputs):
            detections.append({
                "bbox": bbox,
                "det_conf": d_conf,
                **c_out,
            })

        detections.sort(key=lambda d: (d["is_healthy"], -d["cls_conf"]))
        for idx, det in enumerate(detections, 1):
            det["id"] = idx

        diseased_count = sum(1 for d in detections if not d["is_healthy"])
        healthy_count = sum(1 for d in detections if d["is_healthy"])

        return {
            "summary": {
                "total_leaves": len(detections),
                "diseased_count": diseased_count,
                "healthy_count": healthy_count,
                "has_diseased_plant": diseased_count > 0,
                "fallback_whole_image": fallback_whole,
            },
            "detections": detections,
        }

    def annotate_image(self, img_pil: Image.Image, result: dict) -> Image.Image:
        """Ve bounding box do (la benh) va xanh la (la khoe) + thanh tom tat tren dau anh"""
        canvas = img_pil.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        w, h = canvas.size
        stroke = max(2, int(round(min(w, h) / 220)))

        for det in result.get("detections", []):
            x1, y1, x2, y2 = det["bbox"]
            is_healthy = det["is_healthy"]
            color = (22, 163, 74) if is_healthy else (220, 38, 38)
            tag = "KHOE" if is_healthy else "BENH"
            short_cls = det["class_code"].replace("___", " ").replace("_", " ")
            if len(short_cls) > 26:
                short_cls = short_cls[:24] + ".."
            label = f"#{det['id']} [{tag}] {short_cls} ({det['cls_conf']:.0f}%)"

            draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

            tb = draw.textbbox((0, 0), label, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty1 = max(0, y1 - th - 6)
            tx2 = min(w, x1 + tw + 8)
            draw.rectangle([x1, ty1, tx2, ty1 + th + 6], fill=color)
            draw.text((x1 + 4, ty1 + 3), label, fill=(255, 255, 255), font=font)

        summary = result.get("summary", {})
        banner_txt = (
            f"Tong: {summary.get('total_leaves', 0)} la | "
            f"Benh: {summary.get('diseased_count', 0)} | "
            f"Khoe: {summary.get('healthy_count', 0)}"
        )
        tb = draw.textbbox((0, 0), banner_txt, font=font)
        bw, bh = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([0, 0, min(w, bw + 16), bh + 10], fill=(15, 23, 42))
        draw.text((8, 5), banner_txt, fill=(255, 255, 255), font=font)
        return canvas


def resolve_default_classifier() -> str:
    """Uu tien checkpoint duoc chon theo Validation (tranh Test Set Leakage)"""
    candidates = [
        "checkpoints/mixed_balanced_convnext_tiny_strongaug/best_indomain_model.pth",
        "checkpoints/mixed_balanced_convnext_tiny_strongaug/best_crossdomain_model.pth",
        "checkpoints/convnext_domain_adaptation/best_adaptation_model.pth",
        "checkpoints/convnext_tiny_strongaug/best_indomain_model.pth",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[0]


def evaluate_two_stage(detector: TwoStagePlantDetector, test_ann_csv: Path, output_dir: Path, iou_thresh: float = 0.5):
    df = pd.read_csv(test_ann_csv)
    grouped = {fname: g for fname, g in df.groupby("filename")}

    total_gt = 0
    total_pred = 0
    tp_det = 0

    y_true_bin = []
    y_pred_bin = []
    y_true_cls = []
    y_pred_cls = []

    mixed_imgs_total = 0
    mixed_imgs_detected_diseased = 0
    mixed_imgs_detected_both = 0

    for fname, g in grouped.items():
        img_path = g.iloc[0]["image_path"]
        if not os.path.exists(img_path):
            continue
        img_pil = Image.open(img_path).convert("RGB")
        res = detector.predict_image(img_pil)
        preds = [] if res["summary"]["fallback_whole_image"] else res["detections"]

        gt_boxes = g[["xmin", "ymin", "xmax", "ymax"]].values.tolist()
        gt_diseased = g["is_diseased"].astype(int).tolist()
        gt_classes = g["mapped_pv_class"].astype(str).tolist()

        has_gt_dis = any(v == 1 for v in gt_diseased)
        has_gt_hlt = any(v == 0 for v in gt_diseased)
        if has_gt_dis and has_gt_hlt:
            mixed_imgs_total += 1
            if res["summary"]["diseased_count"] > 0:
                mixed_imgs_detected_diseased += 1
            if res["summary"]["diseased_count"] > 0 and res["summary"]["healthy_count"] > 0:
                mixed_imgs_detected_both += 1

        total_gt += len(gt_boxes)
        total_pred += len(preds)

        matched_gt = set()
        for pred in preds:
            best_iou = 0.0
            best_gt_idx = -1
            for gi, gbox in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = compute_iou(pred["bbox"], gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gi
            if best_gt_idx >= 0 and best_iou >= iou_thresh:
                matched_gt.add(best_gt_idx)
                tp_det += 1
                y_true_bin.append(gt_diseased[best_gt_idx])
                y_pred_bin.append(0 if pred["is_healthy"] else 1)
                if gt_classes[best_gt_idx] in detector.classes:
                    y_true_cls.append(gt_classes[best_gt_idx])
                    y_pred_cls.append(pred["class_code"])

    det_prec = (tp_det / total_pred) * 100.0 if total_pred > 0 else 0.0
    det_rec = (tp_det / total_gt) * 100.0 if total_gt > 0 else 0.0

    bin_acc = accuracy_score(y_true_bin, y_pred_bin) * 100.0 if y_true_bin else 0.0
    if y_true_bin:
        b_prec, b_rec, b_f1, _ = precision_recall_fscore_support(
            y_true_bin, y_pred_bin, average="binary", zero_division=0
        )
    else:
        b_prec, b_rec, b_f1 = 0.0, 0.0, 0.0

    cls_acc = accuracy_score(y_true_cls, y_pred_cls) * 100.0 if y_true_cls else 0.0
    mixed_dis_rate = (mixed_imgs_detected_diseased / mixed_imgs_total) * 100.0 if mixed_imgs_total > 0 else 0.0
    mixed_both_rate = (mixed_imgs_detected_both / mixed_imgs_total) * 100.0 if mixed_imgs_total > 0 else 0.0

    metrics = {
        "total_test_images": len(grouped),
        "total_gt_boxes": total_gt,
        "total_pred_boxes": total_pred,
        "matched_boxes_iou50": tp_det,
        "leaf_detection_precision_pct": round(det_prec, 2),
        "leaf_detection_recall_pct": round(det_rec, 2),
        "binary_disease_acc_pct": round(bin_acc, 2),
        "binary_disease_precision_pct": round(float(b_prec) * 100.0, 2),
        "binary_disease_recall_pct": round(float(b_rec) * 100.0, 2),
        "binary_disease_f1_pct": round(float(b_f1) * 100.0, 2),
        "matched_multiclass_acc_pct": round(cls_acc, 2),
        "mixed_health_images_count": mixed_imgs_total,
        "mixed_image_diseased_detection_rate_pct": round(mixed_dis_rate, 2),
        "mixed_image_both_detected_rate_pct": round(mixed_both_rate, 2),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "two_stage_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    if y_true_bin:
        cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
        plt.figure(figsize=(6, 5))
        if sns is not None:
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Khoe (Healthy)", "Benh (Diseased)"],
                        yticklabels=["Khoe (Healthy)", "Benh (Diseased)"])
        else:
            plt.imshow(cm, interpolation="nearest", cmap="Blues")
            plt.colorbar()
            plt.xticks([0, 1], ["Khoe (Healthy)", "Benh (Diseased)"])
            plt.yticks([0, 1], ["Khoe (Healthy)", "Benh (Diseased)"])
            for ii in range(2):
                for jj in range(2):
                    plt.text(jj, ii, str(cm[ii, jj]), ha="center", va="center", color="black")
        plt.title("2-Stage Binary Disease Detection Confusion Matrix", fontsize=12, fontweight="bold")
        plt.xlabel("Predicted")
        plt.ylabel("Ground Truth")
        plt.tight_layout()
        plt.savefig(output_dir / "two_stage_binary_cm.png", dpi=300)
        plt.close()

    print("\n" + "=" * 70)
    print(" ĐÁNH GIÁ HỆ THỐNG 2-STAGE (YOLO LEAF DETECTOR + CONVNEXT-TINY)")
    print("=" * 70)
    for k, v in metrics.items():
        print(f" - {k}: {v}")
    print("=" * 70)


def generate_demo_grid(detector: TwoStagePlantDetector, test_ann_csv: Path, output_path: Path, num_images: int = 6):
    df = pd.read_csv(test_ann_csv)
    stats = df.groupby("filename").agg(
        image_path=("image_path", "first"),
        n_boxes=("is_diseased", "count"),
        n_diseased=("is_diseased", "sum"),
    ).reset_index()
    stats["n_healthy"] = stats["n_boxes"] - stats["n_diseased"]
    stats["is_mixed"] = (stats["n_diseased"] > 0) & (stats["n_healthy"] > 0)
    stats = stats.sort_values(by=["is_mixed", "n_boxes"], ascending=[False, False]).head(num_images)

    n = len(stats)
    cols = min(3, max(1, n))
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for idx, (_, row) in enumerate(stats.iterrows()):
        img_pil = Image.open(row["image_path"]).convert("RGB")
        res = detector.predict_image(img_pil)
        ann = detector.annotate_image(img_pil, res)
        axes[idx].imshow(ann)
        axes[idx].axis("off")
        s = res["summary"]
        axes[idx].set_title(
            f"{row['filename']}\nGT: {int(row['n_diseased'])} benh, {int(row['n_healthy'])} khoe | "
            f"AI: {s['diseased_count']} benh, {s['healthy_count']} khoe",
            fontsize=10, fontweight="bold"
        )

    for j in range(n, len(axes)):
        axes[j].axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[SAVED] Da xuat anh luoi 2-Stage tai: {output_path.resolve()}")


def generate_mixed_health_demo(detector: TwoStagePlantDetector, test_ann_csv: Path, output_dir: Path, num_images: int = 6):
    """
    Ghep cac cap anh thuc te tu tap Test (ben trai: cay/la BENH, ben phai: cay/la KHOE cung hoac khac loai)
    de minh hoa & danh gia dinh luong kha nang phat hien dong thoi cay benh va cay khoe trong cung 1 khung hinh.
    """
    df = pd.read_csv(test_ann_csv)
    img_stats = df.groupby("filename").agg(
        image_path=("image_path", "first"),
        mapped_cls=("mapped_pv_class", "first"),
        n_boxes=("is_diseased", "count"),
        n_diseased=("is_diseased", "sum"),
    ).reset_index()
    img_stats["n_healthy"] = img_stats["n_boxes"] - img_stats["n_diseased"]

    diseased_pool = img_stats[(img_stats["n_diseased"] > 0) & (img_stats["n_healthy"] == 0)].copy()
    healthy_pool = img_stats[(img_stats["n_healthy"] > 0) & (img_stats["n_diseased"] == 0)].copy()
    # Da dang hoa loai benh/cay
    diseased_pool = diseased_pool.drop_duplicates(subset=["mapped_cls"]).reset_index(drop=True)
    healthy_pool = healthy_pool.drop_duplicates(subset=["mapped_cls"]).reset_index(drop=True)

    if len(diseased_pool) == 0 or len(healthy_pool) == 0:
        print("[!] Khong du anh benh & anh khoe rieng le trong test_annotations.csv de tao mixed-health demo.")
        return

    n_pairs = min(num_images, max(len(diseased_pool), len(healthy_pool)))
    target_h = 480
    gap_w = 10

    cols = min(3, max(1, n_pairs))
    rows = (n_pairs + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows))
    axes = np.array(axes).flatten() if n_pairs > 1 else [axes]

    both_detected = 0
    diseased_side_ok = 0
    healthy_side_ok = 0
    records = []

    for i in range(n_pairs):
        d_row = diseased_pool.iloc[i % len(diseased_pool)]
        h_row = healthy_pool.iloc[i % len(healthy_pool)]
        if not os.path.exists(d_row["image_path"]) or not os.path.exists(h_row["image_path"]):
            continue

        d_img = Image.open(d_row["image_path"]).convert("RGB")
        h_img = Image.open(h_row["image_path"]).convert("RGB")

        d_w = max(120, int(round(d_img.width * (target_h / max(d_img.height, 1)))))
        h_w = max(120, int(round(h_img.width * (target_h / max(h_img.height, 1)))))
        d_resz = d_img.resize((d_w, target_h), Image.BILINEAR)
        h_resz = h_img.resize((h_w, target_h), Image.BILINEAR)

        comp = Image.new("RGB", (d_w + gap_w + h_w, target_h), (30, 41, 59))
        comp.paste(d_resz, (0, 0))
        comp.paste(h_resz, (d_w + gap_w, 0))

        res = detector.predict_image(comp)
        ann = detector.annotate_image(comp, res)

        # Kiem tra ben trai (benh) co it nhat 1 box do va ben phai (khoe) co it nhat 1 box xanh
        left_has_dis = any((not d["is_healthy"]) and ((d["bbox"][0] + d["bbox"][2]) / 2.0 < d_w + gap_w / 2.0) for d in res["detections"])
        right_has_hlt = any(d["is_healthy"] and ((d["bbox"][0] + d["bbox"][2]) / 2.0 >= d_w + gap_w / 2.0) for d in res["detections"])
        if left_has_dis:
            diseased_side_ok += 1
        if right_has_hlt:
            healthy_side_ok += 1
        if res["summary"]["diseased_count"] > 0 and res["summary"]["healthy_count"] > 0:
            both_detected += 1

        records.append({
            "pair_id": i + 1,
            "left_diseased_gt": d_row["mapped_cls"],
            "right_healthy_gt": h_row["mapped_cls"],
            "ai_diseased_count": res["summary"]["diseased_count"],
            "ai_healthy_count": res["summary"]["healthy_count"],
            "left_diseased_detected": left_has_dis,
            "right_healthy_detected": right_has_hlt,
        })

        axes[i].imshow(ann)
        axes[i].axis("off")
        s = res["summary"]
        axes[i].set_title(
            f"Pair #{i+1}: [Trai: {d_row['mapped_cls'].split('___')[-1]}] + [Phai: {h_row['mapped_cls']}]\n"
            f"AI phat hien: {s['diseased_count']} BENH (Do) | {s['healthy_count']} KHOE (Xanh)",
            fontsize=9.5, fontweight="bold"
        )

    for j in range(n_pairs, len(axes)):
        axes[j].axis("off")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_png = output_dir / "two_stage_mixed_health_demo.png"
    plt.suptitle("Minh Họa 2-Stage (YOLO + ConvNeXt): Phát Hiện Cây Bệnh Xen Kẽ Cây Khỏe Trong Cùng Khung Hình", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

    summary_metrics = {
        "total_composite_scenes": n_pairs,
        "scenes_detected_both_diseased_and_healthy": both_detected,
        "both_detected_rate_pct": round((both_detected / max(n_pairs, 1)) * 100.0, 2),
        "left_diseased_side_recall_pct": round((diseased_side_ok / max(n_pairs, 1)) * 100.0, 2),
        "right_healthy_side_recall_pct": round((healthy_side_ok / max(n_pairs, 1)) * 100.0, 2),
        "pairs": records,
    }
    out_json = output_dir / "two_stage_mixed_health_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] Da xuat anh Mixed-Health Demo tai: {out_png.resolve()}")
    print(f"[SAVED] Da xuat chi so Mixed-Health tai:  {out_json.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="2-Stage Leaf Detection & Disease Classification")
    parser.add_argument("--yolo_weights", type=str, default="checkpoints/leaf_detector_yolo/best.pt")
    parser.add_argument("--checkpoint", type=str, default=None, help="Classifier checkpoint (.pth)")
    parser.add_argument("--model", type=str, default="convnext_tiny")
    parser.add_argument("--classes_json", type=str, default="data/processed/classes.json")
    parser.add_argument("--shared_classes_json", type=str, default="data/processed/shared_classes.json")
    parser.add_argument("--mask_to_shared", action="store_true",
                        help="Chi cho phep Stage 2 du doan trong 27 lop giao nhau (tranh ao giac lop chi co o Lab)")
    parser.add_argument("--image", type=str, default=None, help="Duong dan 1 anh can phan tich")
    parser.add_argument("--demo_grid", action="store_true", help="Tao luoi anh minh hoa tren PlantDoc Detection Test")
    parser.add_argument("--mixed_health_demo", action="store_true",
                        help="Tao & danh gia luoi anh ghep thuc te co ca la BENH va la KHOE trong cung khung hinh")
    parser.add_argument("--num_images", type=int, default=6)
    parser.add_argument("--evaluate", action="store_true", help="Danh gia dinh luong tren test_annotations.csv")
    parser.add_argument("--test_ann_csv", type=str, default="data/plantdoc_det_yolo/test_annotations.csv")
    parser.add_argument("--output_dir", type=str, default="reports")
    parser.add_argument("--det_conf", type=float, default=0.25)
    parser.add_argument("--disease_threshold", type=float, default=0.35)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.checkpoint or resolve_default_classifier()
    shared_path = args.shared_classes_json if args.mask_to_shared else None
    print(f"[*] Stage 2 Classifier: {ckpt_path} | Mask to shared 27 classes: {bool(shared_path)}")

    detector = TwoStagePlantDetector(
        yolo_weights=args.yolo_weights,
        classifier_checkpoint=ckpt_path,
        classes_json=args.classes_json,
        model_name=args.model,
        device=device,
        det_conf=args.det_conf,
        disease_threshold=args.disease_threshold,
        shared_classes_json=shared_path,
    )

    out_dir = Path(args.output_dir)
    if args.image:
        img_pil = Image.open(args.image).convert("RGB")
        res = detector.predict_image(img_pil)
        ann = detector.annotate_image(img_pil, res)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_img = out_dir / "two_stage_single_prediction.jpg"
        out_json = out_dir / "two_stage_single_prediction.json"
        ann.save(out_img)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(f"[OK] Tong la: {res['summary']['total_leaves']} | Benh: {res['summary']['diseased_count']} | Khoe: {res['summary']['healthy_count']}")
        print(f"[SAVED] Anh: {out_img.resolve()} | JSON: {out_json.resolve()}")

    if args.evaluate:
        evaluate_two_stage(detector, Path(args.test_ann_csv), out_dir)

    if args.demo_grid:
        generate_demo_grid(detector, Path(args.test_ann_csv), out_dir / "two_stage_demo_grid.png", num_images=args.num_images)

    if args.mixed_health_demo:
        generate_mixed_health_demo(detector, Path(args.test_ann_csv), out_dir, num_images=args.num_images)

    if not args.image and not args.evaluate and not args.demo_grid and not args.mixed_health_demo:
        print("[INFO] Hay truyen --image, --demo_grid, --mixed_health_demo hoac --evaluate de chay phan tich 2-Stage.")


if __name__ == "__main__":
    main()
