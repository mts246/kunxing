#!/bin/bash
# 使用 DeBERTa-v3-large 训练多标签任务
# DeBERTa-v3-large: 更强的语言理解能力，专注多标签优化
export CUDA_VISIBLE_DEVICES=1
export TOKENIZERS_PARALLELISM=false  # 消除 tokenizer fork 警告
echo "=========================================="
echo "  多标签任务 - DeBERTa-v3-large"
echo "=========================================="
echo ""
echo "模型配置:"
echo "  - 基模型: microsoft/deberta-v3-large"
echo "  - 参数量: ~435M (比 longformer-base 的 149M 大 3倍)"
echo "  - Max length: 512 (DeBERTa限制)"
echo ""
echo "训练任务 (多标签分类):"
echo "  - weak (弱点属性) - 可选多个元素"
echo "  - resist (抗性属性) - 可选多个元素"
echo ""
echo "注: special_eff 现已改为单标签任务 (6分类)"
echo ""
echo "多标签任务特点:"
echo "  ✓ 使用 Focal Loss 应对类别不平衡"
echo "  ✓ 动态阈值预测"
echo "  ✓ 更多训练轮数 (25 epochs)"
echo ""
echo "注意事项:"
echo "  ⚠️  Max length 512 会截断部分样本 (~40%)"
echo "  ⚠️  需要更多显存 (~16GB)"
echo "  ⚠️  训练速度较慢 (~2.5倍时间)"
echo "  ⚠️  多标签任务本身较难，提升可能有限"
echo ""

# 检查显存
if command -v nvidia-smi &> /dev/null; then
    echo "检查GPU显存..."
    GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    echo "  可用显存: ${GPU_MEM}MB"
    
    if [ "$GPU_MEM" -lt 14000 ]; then
        echo "  ⚠️  警告: 显存可能不足，建议至少 16GB"
        read -p "是否继续? (y/n) " -n 1 -r
        echo ""
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            echo "已取消"
            exit 0
        fi
    fi
    echo ""
fi

echo "开始训练..."
echo ""
OUTPUT_DIR="checkpoints_multi_deberta_v3"
python train_multi.py \
    --train_data data/train/rnd.json \
    --val_data data/val/rnd.json \
    --model_name /data/ght/models/microsoft/deberta-v3-large  \
    --batch_size 12 \
    --epochs 25 \
    --max_length 512 \
    --learning_rate 1.5e-5 \
    --weight_decay 0.01 \
    --warmup_ratio 0.2 \
    --threshold_weak 0.4 \
    --threshold_resist 0.4 \
    --use_dynamic True \
    --margin 0.15 \
    --focal_alpha 0.25 \
    --focal_gamma 2.8 \
    --focal_weight 0.7 \
    --output_dir $OUTPUT_DIR \
    --num_workers 4 \
    --save_every 5 \
    --seed 42

EXIT_CODE=$?

echo ""
if [ $EXIT_CODE -eq 0 ]; then
    echo "=========================================="
    echo "  ✓ 训练完成"
    echo "=========================================="
    echo ""
    echo "模型保存在: $OUTPUT_DIR/"
    echo ""
    echo "下一步："
    echo "  1. 查看结果: cat $OUTPUT_DIR/history.json"
    echo "  2. 对比性能:"
    echo "     - 当前(DeBERTa): cat $OUTPUT_DIR/history.json | grep average"
    echo "     - 基线(Longformer): cat checkpoints_multi/history.json | grep average"
    echo "  3. 优化阈值: python optimize_thresholds.py --model_dir $OUTPUT_DIR"
    echo "  4. 评估模型: python evaluate.py --model_path $OUTPUT_DIR/best_model.pt"
    echo ""
    echo "预期效果："
    echo "  - DeBERTa-v3-large 语言理解能力更强"
    echo "  - 多标签任务可能提升 3-6分 (当前基线低，提升空间大)"
    echo "  - 但 max_length=512 会截断部分样本"
    echo "  - 建议训练后立即进行阈值优化"
    echo ""
    echo "阈值优化命令:"
    echo "  python optimize_thresholds.py \\"
    echo "      --model_dir $OUTPUT_DIR \\"
    echo "      --val_dir data/val"
    echo ""
else
    echo "=========================================="
    echo "  ✗ 训练失败 (exit code: $EXIT_CODE)"
    echo "=========================================="
    exit $EXIT_CODE
fi

