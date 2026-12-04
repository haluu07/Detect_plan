#!/usr/bin/env bash
# ==============================================================================
# SCRIPT CHAY TOAN BO THUC NGHIEM DONG NHAT 20 EPOCHS TREN LINUX GPU SERVER
# Bao gom:
#   - Exp 1: Lab -> Field (MobileNetV2, ResNet-50, ConvNeXt-Tiny)
#   - Exp 2: Field -> Lab (Chieu nguoc: ResNet-50, ConvNeXt-Tiny)
#   - Exp 3: Domain Adaptation (Few-shot Field Fine-tuning)
#   - Exp 4: Mixed-Domain Research (Naive vs Domain-Balanced Sampler)
#   - Exp 5: 2-Stage Multi-Leaf Detection (YOLO Leaf Detector + ConvNeXt-Tiny)
# ==============================================================================

set -e

echo "======================================================================"
echo " PLANT DISEASE RECOGNITION & CROSS-DOMAIN RESEARCH (UNIFIED 20 EPOCHS)"
echo "======================================================================"

GPU_ID=0
BATCH_SIZE=32
EPOCHS=20
PATIENCE=0
LR=1e-4
SEED=42

echo -e "\n[*] Kiem tra trang thai GPU:"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
else
    echo -e "\n[LỖI] Không tìm thấy nvidia-smi / GPU NVIDIA!"
    exit 1
fi

echo -e "\n[Buoc 1] Cai dat dependencies..."
pip install -r requirements.txt

echo -e "\n[Buoc 2] Tai va tien xu ly du lieu Classification + YOLO Detection..."
python scripts/download_datasets.py
python scripts/prepare_datasets.py --seed $SEED
python scripts/prepare_detection_dataset.py --seed $SEED

echo -e "\n[Buoc 3] Chay Baseline Traditional ML (HOG + SVM)..."
python src/baseline_hog_svm.py --max_train_samples 15000

echo -e "\n[Exp 1] Lab -> Field (20 Epochs & StrongAug dong nhat)..."
python src/train.py --model mobilenet_v2 --experiment_mode lab_to_field --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID
python src/train.py --model resnet50 --experiment_mode lab_to_field --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID
python src/train.py --model convnext_tiny --experiment_mode lab_to_field --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID

echo -e "\n[Exp 2] Chieu nguoc Field -> Lab (20 Epochs & StrongAug dong nhat)..."
python src/train.py --model mobilenet_v2 --experiment_mode field_to_lab --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID
python src/train.py --model resnet50 --experiment_mode field_to_lab --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID
python src/train.py --model convnext_tiny --experiment_mode field_to_lab --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID

echo -e "\n[Exp 3] Supervised Domain Adaptation (20 Epochs)..."
python src/domain_adaptation.py --epochs $EPOCHS --lr 3e-5 --seed $SEED --gpu_id $GPU_ID

echo -e "\n[Exp 4] Mixed-Domain Research: Naive vs Balanced (20 Epochs)..."
python src/train.py --model convnext_tiny --experiment_mode mixed_naive --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID
python src/train.py --model convnext_tiny --experiment_mode mixed_balanced --field_ratio 0.5 --epochs $EPOCHS --patience $PATIENCE --batch_size $BATCH_SIZE --lr $LR --seed $SEED --strong_aug --gpu_id $GPU_ID

echo -e "\n[Exp 5] 2-Stage Multi-Leaf Detection (YOLO + ConvNeXt-Tiny)..."
python src/train_leaf_detector.py --epochs 30 --patience 0 --batch 16 --seed $SEED --gpu_id $GPU_ID
python src/detect_and_classify.py --evaluate --demo_grid --mixed_health_demo --mask_to_shared --num_images 6 --gpu_id $GPU_ID

echo -e "\n[Buoc Cuoi] Danh gia Cross-Domain (Validation-selected checkpoints) va xuat bieu do tong hop..."
python src/evaluate_cross_domain.py --checkpoint checkpoints/mobilenet_v2_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/resnet50_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/convnext_tiny_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/field_to_lab_mobilenet_v2_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/field_to_lab_resnet50_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/field_to_lab_convnext_tiny_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/convnext_domain_adaptation/best_adaptation_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/mixed_naive_convnext_tiny_strongaug/best_indomain_model.pth --gpu_id $GPU_ID
python src/evaluate_cross_domain.py --checkpoint checkpoints/mixed_balanced_convnext_tiny_strongaug/best_indomain_model.pth --gpu_id $GPU_ID

python src/plot_results.py --multi_compare --output reports/unified_20epoch_curves.png
python scripts/plot_comparison.py

echo "======================================================================"
echo " TOAN BO THUC NGHIEM HOAN TAT! KET QUA DUOC LUU TAI reports/"
echo "======================================================================"
