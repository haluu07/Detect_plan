# Plant Disease Recognition, Cross-Domain Generalization & 2-Stage Multi-Leaf Detection
**Nhận dạng bệnh cây trồng, đánh giá tổng quát hóa hai chiều (Lab $\leftrightarrow$ Field), trộn dữ liệu cân bằng miền & phát hiện cây bệnh trong ảnh đa lá**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/haluu07/Detect_plan/blob/main/notebooks/Colab_Train_All.ipynb)

---

## 📌 1. Tổng Quan Nghiên Cứu & 4 Hướng Mở Rộng Theo Góp Ý Chuyên Môn

### 1.1. Hai chiều kiểm thử liên miền (Bidirectional Cross-Domain)
* **Chiều xuôi (`lab_to_field`)**: Huấn luyện trên **PlantVillage** (phòng lab, nền phẳng, ~54.305 ảnh) $\rightarrow$ kiểm thử trên **PlantDoc** (ảnh thực địa). Mô hình dễ mắc **Shortcut Learning** (học vẹt viền lá/nền lab).
* **Chiều ngược (`field_to_lab`)**: Huấn luyện trên **PlantDoc Train** (ảnh thực địa, giàu nhiễu nền tự nhiên) $\rightarrow$ kiểm thử trên **PlantVillage Shared Classes Test** (chỉ tính các lớp giao nhau giữa hai bộ dữ liệu để đánh giá công bằng, tránh bị 0% ở ~12 lớp không tồn tại trong PlantDoc).

### 1.2. Nghiên cứu trộn dữ liệu Thực địa + Phòng Lab (`mixed_naive` vs `mixed_balanced`)
* **Bài toán mất cân bằng miền (~16:1)**: Tập Train PlantVillage có ~38.013 ảnh trong khi PlantDoc Train chỉ có ~2.000 ảnh.
* Nếu trộn thẳng (**Mixed Naive**), mỗi batch có >94% ảnh phòng lab khiến gradient vẫn bị chi phối bởi phông nền lab.
* Giải pháp nghiên cứu đối chứng (**Mixed Domain-Balanced**): sử dụng `WeightedRandomSampler` cân bằng tỷ lệ lấy mẫu hai miền (mặc định `--field_ratio 0.5`: 50% Lab / 50% Field trong mỗi batch), giữ tách biệt hoàn toàn các tập Test (`plantvillage_test.csv` và `plantdoc_test.csv`) để đánh giá khách quan.

### 1.3. Phát hiện cây bệnh trong ảnh có cả cây khỏe (2-Stage Detection)
* Thay vì chỉ phân loại 1 nhãn cho cả bức ảnh, hệ thống nâng cấp thành kiến trúc **2-Stage**:
  1. **Stage 1 (`src/train_leaf_detector.py`)**: Huấn luyện **YOLO 1-class (`leaf`)** trên bộ `PlantDoc-Object-Detection-Dataset` để định vị từng chiếc lá/cây trong ảnh thực địa.
  2. **Stage 2 (`src/detect_and_classify.py`)**: Cắt từng vùng lá đã phát hiện đưa qua **ConvNeXt-Tiny** kết hợp **Binary Disease Aggregation** (`disease_prob_total >= 0.35`) để gắn nhãn từng vùng thành **BỆNH (khung đỏ)** hoặc **KHỎE MẠNH (khung xanh)** ngay trong cùng một bức ảnh.
* Tích hợp sẵn vào giao diện Web & API (`POST /predict_multi` trong `deploy/app_api.py`).

### 1.4. Quy chuẩn đồng nhất 20 Epochs, Validation-only Selection & Data Augmentation (`--strong_aug`)
* Tất cả các thực nghiệm phân loại (`MobileNetV2`, `ResNet-50`, `ConvNeXt-Tiny`, `Field→Lab`, `Supervised Domain Adaptation`, `Mixed Naive`, `Mixed Balanced`) đều được chuẩn hóa chạy **đồng nhất 20 epochs** và **dùng chung Strong Augmentation (`--strong_aug`)** (`--epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42`) để đảm bảo so sánh giữa các kiến trúc mô hình và chiến lược hoàn toàn công bằng.
* **Chống rò rỉ dữ liệu Test (Zero Test-Set Leakage)**: Checkpoint tốt nhất (`best_indomain_model.pth` / `best_adaptation_model.pth`) được chọn **nghiêm ngặt chỉ dựa trên tập Validation (`val_acc`)**. Toàn bộ chỉ số Lab Test và Field Test trong bảng tổng hợp đều được đánh giá tại **cùng một `Selected Epoch`** duy nhất.
* Tắt Early Stopping mặc định (`--patience 0`) để trục hoành trên đồ thị Learning Curve đồng nhất 1..20.

---

## 📂 2. Cấu Trúc Dự Án

```text
Detect_plan/
├── configs/
│   └── class_mapping.json             # Mapping chuẩn hóa nhãn PlantDoc <-> PlantVillage
├── data/
│   ├── plantvillage/                  # Ảnh phòng lab PlantVillage (~54.305 ảnh, 38 lớp)
│   ├── plantdoc/                      # Ảnh thực địa PlantDoc (train/ & test/)
│   ├── plantdoc_detection/            # Ảnh thực địa kèm bounding box
│   ├── plantdoc_det_yolo/             # Dữ liệu YOLO 1-class 'leaf' + test_annotations.csv
│   └── processed/                     # CSV splits (Lab, Field, Shared, Mixed) & classes JSON
├── scripts/
│   ├── download_datasets.py           # Tải PlantVillage, PlantDoc & PlantDoc-Object-Detection
│   ├── prepare_datasets.py            # Chia tập không rò rỉ (Lab, Field, Shared, Mixed)
│   ├── prepare_detection_dataset.py   # Tạo dataset YOLO 1-class 'leaf' cho Stage 1
│   ├── plot_comparison.py             # Tổng hợp bảng CSV/MD & biểu đồ cột so sánh
│   └── run_experiments.sh             # Script chạy toàn bộ thực nghiệm trên Linux GPU
├── src/
│   ├── dataset.py                     # PyTorch Dataset + WeightedRandomSampler cho 4 chế độ
│   ├── models.py                      # Model Factory: MobileNetV2, ResNet-50, ConvNeXt-Tiny, Swin
│   ├── baseline_hog_svm.py            # Baseline truyền thống HOG + Color Hist + SVM
│   ├── train.py                       # Pipeline train đồng nhất 20 epochs (4 experiment modes)
│   ├── domain_adaptation.py           # Few-shot Fine-tuning đồng nhất 20 epochs
│   ├── evaluate_cross_domain.py       # Đánh giá trên cả Lab (38 lớp), Lab Shared & Field Test
│   ├── train_leaf_detector.py         # Huấn luyện Stage 1: YOLO 1-class Leaf Detector
│   ├── detect_and_classify.py         # Pipeline 2-Stage (YOLO + ConvNeXt) + Evaluation & Demo Grid
│   ├── explainability_gradcam.py      # Trực quan hóa Grad-CAM
│   ├── predict.py                     # Demo chẩn đoán 1 ảnh hoặc Grid Gallery
│   └── plot_results.py                # Vẽ Learning Curves đơn & Overlay 20 epochs
├── deploy/
│   ├── app_api.py                     # FastAPI Backend (/predict cho 1 lá & /predict_multi cho 2-Stage)
│   ├── export_onnx.py                 # Xuất mô hình ONNX cho Mobile/Edge
│   └── templates/index.html           # Giao diện Web Demo hỗ trợ cả 2 chế độ
├── requirements.txt
└── run_experiments.bat                # Script chạy tự động trên Windows
```

---

## 🛠️ 3. Hướng Dẫn Chạy Từ A-Z Trên Server GPU

### Bước 1: Cài đặt môi trường
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Bước 2: Tải và chuẩn bị toàn bộ dữ liệu (Classification + Detection)
```bash
python scripts/download_datasets.py
python scripts/prepare_datasets.py --seed 42
python scripts/prepare_detection_dataset.py --seed 42
```

### Bước 3: Chạy Baseline truyền thống (HOG + SVM)
```bash
python src/baseline_hog_svm.py --max_train_samples 15000
```

### Bước 4: Thực nghiệm 1 — Chiều xuôi `Lab → Field` (Đồng nhất 20 Epochs & StrongAug)
```bash
python src/train.py --model mobilenet_v2 --experiment_mode lab_to_field --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
python src/train.py --model resnet50 --experiment_mode lab_to_field --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
python src/train.py --model convnext_tiny --experiment_mode lab_to_field --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
```

### Bước 5: Thực nghiệm 2 — Chiều ngược `Field → Lab` (Đồng nhất 20 Epochs & StrongAug)
```bash
python src/train.py --model mobilenet_v2 --experiment_mode field_to_lab --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
python src/train.py --model resnet50 --experiment_mode field_to_lab --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
python src/train.py --model convnext_tiny --experiment_mode field_to_lab --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
```

### Bước 6: Thực nghiệm 3 — Supervised Domain Adaptation (Fine-Tuning, 20 Epochs)
```bash
python src/domain_adaptation.py --epochs 20 --lr 3e-5 --seed 42
```

### Bước 7: Thực nghiệm 4 — Trộn dữ liệu `Mixed Naive` vs `Mixed Balanced` (20 Epochs)
```bash
python src/train.py --model convnext_tiny --experiment_mode mixed_naive --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
python src/train.py --model convnext_tiny --experiment_mode mixed_balanced --field_ratio 0.5 --epochs 20 --patience 0 --batch_size 32 --lr 1e-4 --seed 42 --strong_aug
```

### Bước 8: Thực nghiệm 5 — Phát hiện đa lá bệnh & khỏe trong cùng ảnh (2-Stage YOLO + ConvNeXt)
```bash
python src/train_leaf_detector.py --epochs 30 --patience 0 --batch 16 --seed 42
python src/detect_and_classify.py --evaluate --demo_grid --mixed_health_demo --mask_to_shared --num_images 6
```

### Bước 9: Đánh giá tổng hợp (Validation-Selected Checkpoints) & Xuất biểu đồ so sánh
```bash
python src/evaluate_cross_domain.py --checkpoint checkpoints/mobilenet_v2_strongaug/best_indomain_model.pth
python src/evaluate_cross_domain.py --checkpoint checkpoints/resnet50_strongaug/best_indomain_model.pth
python src/evaluate_cross_domain.py --checkpoint checkpoints/convnext_tiny_strongaug/best_indomain_model.pth
python src/evaluate_cross_domain.py --checkpoint checkpoints/field_to_lab_convnext_tiny_strongaug/best_indomain_model.pth
python src/evaluate_cross_domain.py --checkpoint checkpoints/convnext_domain_adaptation/best_adaptation_model.pth
python src/evaluate_cross_domain.py --checkpoint checkpoints/mixed_naive_convnext_tiny_strongaug/best_indomain_model.pth
python src/evaluate_cross_domain.py --checkpoint checkpoints/mixed_balanced_convnext_tiny_strongaug/best_indomain_model.pth

python src/plot_results.py --multi_compare --output reports/unified_20epoch_curves.png
python scripts/plot_comparison.py
```

---

## 📊 4. Khung Bảng Kết Quả Đồng Nhất 20 Epochs (Cập Nhật Sau Khi Train)

| Thực Nghiệm / Chiến Lược | Chế Độ (`mode`) | Epochs | Lab Acc (%) | Lab Shared Acc (%) | Field Acc (%) | Nhận Xét Khoa Học |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **MobileNetV2 Baseline** | `lab_to_field` | 20 | *(chờ đo)* | *(chờ đo)* | *(chờ đo)* | Đối chứng mạng nhẹ |
| **ResNet-50 Baseline** | `lab_to_field` | 20 | *(chờ đo)* | *(chờ đo)* | *(chờ đo)* | Baseline chuẩn |
| **ConvNeXt-Tiny + StrongAug** | `lab_to_field` | 20 | *(chờ đo)* | *(chờ đo)* | *(chờ đo)* | Đề xuất Zero-shot |
| **ResNet-50 (Chiều ngược)** | `field_to_lab` | 20 | — | *(chờ đo)* | *(chờ đo)* | Train Field $\rightarrow$ Test Lab Shared |
| **ConvNeXt-Tiny (Chiều ngược)** | `field_to_lab` | 20 | — | *(chờ đo)* | *(chờ đo)* | Đánh giá tổng quát chiều ngược |
| **ConvNeXt + Domain Adaptation** | `domain_adaptation` | 20 | *(chờ đo)* | *(chờ đo)* | *(chờ đo)* | Fine-tune thích ứng miền |
| **ConvNeXt Mixed Naive** | `mixed_naive` | 20 | *(chờ đo)* | *(chờ đo)* | *(chờ đo)* | Gộp thẳng (lệch ~16:1 Lab:Field) |
| **ConvNeXt Mixed Balanced** | `mixed_balanced` | 20 | *(chờ đo)* | *(chờ đo)* | *(chờ đo)* | Cân bằng 50% Lab / 50% Field mỗi batch |
