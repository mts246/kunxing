#!/bin/bash
# 仅训练多标签任务 - 使用独立训练脚本
# 适用场景：多标签任务得分较低，需要专门优化
OUTPUT_DIR="checkpoints_multi_constant_thresholds"
echo "=========================================="
echo "  训练模式: 仅多标签任务"
echo "=========================================="
echo ""
echo "将训练以下多标签任务 (共2个):"
echo "  - weak (弱点属性) - 可选多个元素"
echo "  - resist (抗性属性) - 可选多个元素"
echo ""
echo "注: special_eff 现已改为单标签任务 (6分类)"
echo ""
echo "注意: 单标签任务 (best_atk_spd, slow_eff, occurrence, special_eff) 不会被训练"
echo ""

python train_multi.py \
    --train_data data/train/rnd.json \
    --val_data data/val/rnd.json \
    --model_name allenai/longformer-base-4096 \
    --batch_size 16 \
    --epochs 20 \
    --max_length 1024 \
    --learning_rate 2e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.15 \
    --threshold_weak 0.4 \
    --threshold_resist 0.4 \
    --threshold_special 0.6 \
    --use_dynamic True \
    --margin 0.15 \
    --focal_alpha 0.25 \
    --focal_gamma 2.5 \
    --focal_weight 0.6 \
    --output_dir $OUTPUT_DIR \
    --num_workers 4 \
    --save_every 5 \
    --seed 42

echo ""
echo "=========================================="
echo "  训练完成"
echo "=========================================="
echo ""
echo "模型保存在: $OUTPUT_DIR/"
echo ""
echo "下一步："
echo "  1. 查看结果: cat $OUTPUT_DIR/history.json"
echo "  2. 查看训练任务: grep 'tasks' $OUTPUT_DIR/history.json"
echo "  3. 优化阈值: python optimize_thresholds.py --model_dir $OUTPUT_DIR"
echo "  4. 评估模型: python evaluate.py --model_path $OUTPUT_DIR/best_model.pt"
echo ""

