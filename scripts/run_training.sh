#!/bin/bash

# 怪物属性预测 - 训练脚本
# 使用DeBERTa-v3-base模型

echo "=========================================="
echo "  开始训练怪物属性预测模型"
echo "=========================================="

# 设置参数
# 选项1: Longformer (推荐，支持4096 tokens长文本)
MODEL_NAME="allenai/longformer-base-4096"
MAX_LENGTH=3072
BATCH_SIZE=4  # Longformer需要更多显存，减小batch size

# 选项2: DeBERTa-v3 (只能用512 tokens，会截断99.9%的样本)
# MODEL_NAME="microsoft/deberta-v3-base"
# MAX_LENGTH=512
# BATCH_SIZE=4

TRAIN_DATA="/home/cervol/infer/data/train/rnd.json"
VAL_DATA="/home/cervol/infer/data/val/rnd.json"
OUTPUT_DIR="/home/cervol/infer/checkpoints"
EPOCHS=10
LEARNING_RATE=2e-5

# 预测解码方法（动态方法 vs 固定阈值）
USE_DYNAMIC=true           # 使用动态概率差方法（推荐，能更好地选到3个元素）
MARGIN=0.15                # 动态方法的概率差阈值（0.10-0.20，默认0.15）

# 多标签属性的特定阈值（仅在USE_DYNAMIC=false时使用）
THRESHOLD_WEAK=0.3         # weak阈值（原始0.55，初期用0.4）
THRESHOLD_RESIST=0.3       # resist阈值（原始0.6，初期用0.4）
THRESHOLD_SPECIAL=0.5      # special_eff阈值（原始0.85，用0.6）

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 开始训练
python train.py \
    --train_data $TRAIN_DATA \
    --val_data $VAL_DATA \
    --model_name $MODEL_NAME \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --learning_rate $LEARNING_RATE \
    --max_length $MAX_LENGTH \
    --output_dir $OUTPUT_DIR \
    --num_workers 16 \
    --save_every 2 \
    --warmup_ratio 0.1 \
    --weight_decay 0.01 \
    --dropout 0.1 \
    --focal_weight 0.5 \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --use_dynamic $USE_DYNAMIC \
    --margin $MARGIN \
    --threshold 0.5 \
    --threshold_weak $THRESHOLD_WEAK \
    --threshold_resist $THRESHOLD_RESIST \
    --threshold_special $THRESHOLD_SPECIAL \
    --seed 42

echo ""
echo "=========================================="
echo "  训练完成！"
echo "  模型保存在: $OUTPUT_DIR/best_model.pt"
echo "=========================================="

