#!/bin/bash
# 使用优化后的配置训练模型（dataset_v2 + 优化参数）

echo "=========================================="
echo "  优化训练配置"
echo "=========================================="
echo ""

# 检查是否在正确的目录
if [ ! -f "model.py" ]; then
    echo "❌ 错误：请在 /home/cervol/infer 目录下运行此脚本"
    exit 1
fi

# 检查 dataset_v2.py 是否存在
if [ ! -f "dataset_v2.py" ]; then
    echo "❌ 错误：dataset_v2.py 不存在"
    echo "   请先创建该文件（参考 ACTION_PLAN.md）"
    exit 1
fi

echo "优化说明："
echo "  ✓ 使用智能句子提取（dataset_v2）"
echo "  ✓ 信噪比: 13% → 70%+"
echo "  ✓ 序列长度: 1548 → ~400 tokens"
echo "  ✓ Batch size: 4 → 16"
echo "  ✓ 学习率: 2e-5 → 3e-5"
echo "  ✓ 预期收敛速度提升: 8-10倍"
echo ""

# 询问是否测试数据集
read -p "是否先测试数据集质量？(y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "测试数据集..."
    python test_dataset_v2.py
    echo ""
    read -p "测试结果满意吗？继续训练？(y/n) " -n 1 -r
    echo ""
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "已取消"
        exit 0
    fi
fi

# 询问是否清理旧检查点
echo ""
read -p "是否清理旧检查点？(y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "清理旧检查点..."
    rm -rf checkpoints/*.pt
    rm -rf checkpoints/history.json
    echo "✓ 清理完成"
fi

echo ""
echo "=========================================="
echo "  开始训练"
echo "=========================================="
echo ""

# 训练参数
TRAIN_DATA="/home/cervol/infer/data/train/rnd.json"
VAL_DATA="/home/cervol/infer/data/val/rnd.json"
MODEL_NAME="allenai/longformer-base-4096"
BATCH_SIZE=16           # 从4增加到16
EPOCHS=15
MAX_LENGTH=1024         # 从4096减少到1024
LEARNING_RATE=3e-5      # 从2e-5提高到3e-5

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
echo "  - 数据集: MonsterDatasetV2 (智能提取)"
echo "  - Batch size: $BATCH_SIZE (↑4x)"
echo "  - Max length: $MAX_LENGTH (↓4x)"
echo "  - Learning rate: $LEARNING_RATE (↑1.5x)"
echo "  - Epochs: $EPOCHS"
echo ""

# 修改 train.py 使用 dataset_v2
echo "修改 train.py 使用 MonsterDatasetV2..."

# 备份原始文件
if [ ! -f "train.py.backup" ]; then
    cp train.py train.py.backup
    echo "✓ 已备份 train.py → train.py.backup"
fi

# 使用 sed 替换 dataset 导入
sed -i 's/from dataset import MonsterDataset/from dataset_v2 import MonsterDatasetV2 as MonsterDataset/g' train.py

echo "✓ 已修改 train.py"
echo ""

# 开始训练
echo "开始训练..."
echo ""

python train.py \
    --train_data "$TRAIN_DATA" \
    --val_data "$VAL_DATA" \
    --model_name "$MODEL_NAME" \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --max_length $MAX_LENGTH \
    --learning_rate $LEARNING_RATE \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --threshold_weak 0.4 \
    --threshold_resist 0.4 \
    --threshold_special 0.6 \
    --use_dynamic True \
    --margin 0.15 \
    --focal_alpha 0.25 \
    --focal_gamma 2.0 \
    --focal_weight 0.5 \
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
echo "预期效果："
echo "  Epoch 1: val_score > 30 (原来约25)"
echo "  Epoch 5: val_score > 50 (原来约35)"
echo "  Epoch 8-10: val_score 55-60"
echo ""

# 恢复原始 train.py（可选）
read -p "是否恢复原始 train.py？(y/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    mv train.py.backup train.py
    echo "✓ 已恢复原始 train.py"
else
    echo "保留修改后的 train.py"
fi

