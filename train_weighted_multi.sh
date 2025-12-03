#!/bin/bash
# 训练全部任务，但给多标签任务更高权重
# 适用场景：单标签已经较好，希望在保持单标签性能的同时提升多标签

echo "=========================================="
echo "  训练模式: 全部任务 (多标签加权)"
echo "=========================================="
echo ""
echo "将训练所有任务，但给多标签任务 1.5x 权重:"
echo ""
echo "单标签任务 (权重 1.0x):"
echo "  - best_atk_spd"
echo "  - slow_eff"
echo "  - occurrence"
echo ""
echo "多标签任务 (权重 1.5x):"
echo "  - weak"
echo "  - resist"
echo "  - special_eff"
echo ""

python train.py \
    --train_data data/train/rnd.json \
    --val_data data/val/rnd.json \
    --model_name allenai/longformer-base-4096 \
    --batch_size 16 \
    --epochs 20 \
    --max_length 1024 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.15 \
    --focal_alpha 0.25 \
    --focal_gamma 2.5 \
    --focal_weight 0.6 \
    --train_mode all \
    --multilabel_weight 1.5 \
    --output_dir checkpoints_weighted \
    --num_workers 4 \
    --save_every 5 \
    --seed 42

echo ""
echo "=========================================="
echo "  训练完成"
echo "=========================================="
echo ""
echo "模型保存在: checkpoints_weighted/"
echo ""
echo "下一步："
echo "  1. 查看结果: cat checkpoints_weighted/history.json"
echo "  2. 优化阈值: python optimize_thresholds.py --model_dir checkpoints_weighted"
echo "  3. 评估模型: python evaluate.py --model_path checkpoints_weighted/best_model.pt"
echo ""

