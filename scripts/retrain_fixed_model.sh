#!/bin/bash
# 使用修复后的模型重新训练

echo "=========================================="
echo "  重新训练修复后的模型"
echo "=========================================="
echo ""

# 检查是否在正确的目录
if [ ! -f "model.py" ]; then
    echo "❌ 错误：请在 /home/cervol/infer 目录下运行此脚本"
    exit 1
fi

# 询问是否清理旧检查点
echo "修复说明："
echo "  - 已修复 predict 方法的激活函数问题"
echo "  - 单标签属性现在使用 softmax（正确）"
echo "  - 多标签属性现在使用 sigmoid（正确）"
echo ""
echo "旧的检查点与新模型不兼容，建议清理。"
echo ""
read -p "是否清理旧的检查点？(y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "清理旧检查点..."
    rm -rf checkpoints/*.pt
    rm -rf checkpoints/history.json
    echo "✓ 清理完成"
else
    echo "保留旧检查点（可能导致混淆）"
fi

echo ""
echo "=========================================="
echo "  开始训练"
echo "=========================================="
echo ""

# 设置训练参数
TRAIN_DATA="/home/cervol/infer/data/train/rnd.json"
VAL_DATA="/home/cervol/infer/data/val/rnd.json"
MODEL_NAME="allenai/longformer-base-4096"
BATCH_SIZE=4
EPOCHS=15
MAX_LENGTH=4096

# 检查数据文件
if [ ! -f "$TRAIN_DATA" ]; then
    echo "❌ 错误：训练数据不存在: $TRAIN_DATA"
    exit 1
fi

if [ ! -f "$VAL_DATA" ]; then
    echo "❌ 错误：验证数据不存在: $VAL_DATA"
    exit 1
fi

echo "训练配置："
echo "  - 模型: $MODEL_NAME"
echo "  - Batch size: $BATCH_SIZE"
echo "  - Epochs: $EPOCHS"
echo "  - Max length: $MAX_LENGTH"
echo ""

# 开始训练
python train.py \
    --train_data "$TRAIN_DATA" \
    --val_data "$VAL_DATA" \
    --model_name "$MODEL_NAME" \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --max_length $MAX_LENGTH \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --threshold_weak 0.4 \
    --threshold_resist 0.4 \
    --threshold_special 0.6 \
    --use_dynamic True \
    --margin 0.15 \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --focal_weight 0.0 \
    --output_dir ./checkpoints \
    --num_workers 4 \
    --save_every 5 \
    --seed 42

echo ""
echo "=========================================="
echo "  训练完成！"
echo "=========================================="
echo ""
echo "查看结果："
echo "  - 最佳模型: ./checkpoints/best_model.pt"
echo "  - 训练历史: ./checkpoints/history.json"
echo ""
echo "预期改进："
echo "  - weak:         27 → 40-50"
echo "  - resist:       25 → 40-50"
echo "  - special_eff:  13 → 30-40"
echo "  - 平均得分:     37 → 50-60+"
echo ""

