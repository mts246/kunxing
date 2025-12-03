#!/bin/bash
# 仅训练单标签任务 - 使用独立训练脚本
# 适用场景：单标签任务需要专门优化
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false  # 消除 tokenizer fork 警告
output_dir="checkpoints_single_v3"
echo "=========================================="
echo "  训练模式: 仅单标签任务"
echo "=========================================="
echo ""
echo "将训练以下单标签任务 (共4个):"
echo "  - best_atk_spd (最佳攻击速度) - 3分类"
echo "  - slow_eff (减速效果) - 3分类"
echo "  - occurrence (出现模式) - 5分类"
echo "  - special_eff (特殊效果) - 6分类 ⭐ 包括'None'类"
echo ""
echo "注意: 多标签任务 (weak, resist) 不会被训练"
echo ""

python train_single.py \
    --train_data data/train/rnd.json \
    --val_data data/val/rnd.json \
    --model_name /home/genghaotian/.cache/huggingface/hub/models--allenai--longformer-base-4096/snapshots/301e6a42cb0d9976a6d6a26a079fef81c18aa895 \
    --batch_size 16 \
    --epochs 15 \
    --max_length 1024 \
    --learning_rate 3e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.1 \
    --output_dir $output_dir \
    --num_workers 4 \
    --save_every 5 \
    --seed 42

echo ""
echo "=========================================="
echo "  训练完成"
echo "=========================================="
echo ""
echo "模型保存在: $output_dir/"
echo ""
echo "下一步："
echo "  1. 查看结果: cat $output_dir/history.json"
echo "  2. 查看训练任务: grep 'tasks' $output_dir/history.json"
echo "  3. 评估模型: python evaluate.py --model_path $output_dir/best_model.pt"
echo ""

