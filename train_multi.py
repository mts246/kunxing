"""
多标签任务专用训练脚本
只训练: weak, resist
注: special_eff 已改为单标签任务，在 train_single.py 中训练
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import logging
from pathlib import Path

from dataset_v3 import MonsterDatasetV3 as MonsterDataset, evaluate_prediction
from model import MonsterAttributePredictor, HybridLoss

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ⭐ 多标签任务列表（special_eff已改为单标签6分类）
MULTI_LABEL_TASKS = ['weak', 'resist']


def train_epoch(model, dataloader, optimizer, scheduler, criterion, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} - Training")
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # 前向传播
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        
        # 计算损失(只计算多标签任务)
        loss = criterion(logits, labels)
        
        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss


def evaluate(model, dataloader, dataset, device, threshold=0.5, thresholds=None, 
             use_dynamic=True, margin=0.15):
    """评估模型(只评估多标签任务)"""
    model.eval()
    all_scores = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # 预测
            probs = model.predict(input_ids, attention_mask, threshold)
            probs = probs.cpu()
            
            # 解码预测(只解码多标签任务)
            for i in range(len(probs)):
                pred_label = dataset.decode_prediction(
                    probs[i], threshold, thresholds, 
                    use_dynamic=use_dynamic, margin=margin
                )
                
                # 重建true_label字典(只包含多标签任务)
                offset = 0
                true_label_dict = {}
                for key in dataset.label_keys:
                    mapping = dataset.label_mappings[key]
                    num_classes = len(mapping)
                    
                    # 只处理多标签任务
                    if key in MULTI_LABEL_TASKS:
                        label_vector = batch['labels'][i][offset:offset + num_classes]
                        selected = [mapping[j] for j in range(num_classes) if label_vector[j] > 0.5]
                        true_label_dict[key] = selected
                    
                    offset += num_classes
                
                # 计算得分(只计算多标签任务)
                scores = {}
                for key in MULTI_LABEL_TASKS:
                    pred = pred_label.get(key, [])
                    true = true_label_dict.get(key, [])
                    pred_set = set(pred)
                    true_set = set(true)
                    intersection = len(pred_set & true_set)
                    union = len(pred_set | true_set)
                    scores[key] = (intersection / union if union > 0 else 1.0) * 100
                
                all_scores.append(scores)
    
    # 计算平均得分(只包含多标签任务)
    avg_scores = {}
    for key in MULTI_LABEL_TASKS:
        avg_scores[key] = np.mean([s[key] for s in all_scores])
    avg_scores['average'] = np.mean([avg_scores[k] for k in MULTI_LABEL_TASKS])
    
    return avg_scores


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    logger.info(f"Training mode: MULTI-LABEL ONLY")
    logger.info(f"Tasks: {', '.join(MULTI_LABEL_TASKS)}")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载tokenizer
    logger.info(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # 加载数据集
    logger.info("Loading datasets...")
    train_dataset = MonsterDataset(
        args.train_data,
        tokenizer,
        max_length=args.max_length
    )
    
    val_dataset = MonsterDataset(
        args.val_data,
        tokenizer,
        max_length=args.max_length
    )
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    
    # 创建dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    # 创建模型
    logger.info(f"Creating model: {args.model_name}")
    model = MonsterAttributePredictor(
        model_name=args.model_name,
        num_labels_per_attr=train_dataset.num_labels_per_attr,
        dropout=args.dropout
    )
    model.to(device)
    
    # 创建优化器和调度器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps
    )
    
    # 创建损失函数(只训练多标签任务)
    logger.info("Using HybridLoss with train_mode='multi'")
    logger.info(f"Focal Loss: alpha={args.focal_alpha}, gamma={args.focal_gamma}, weight={args.focal_weight}")
    
    criterion = HybridLoss(
        num_labels_per_attr=train_dataset.num_labels_per_attr,
        alpha=args.focal_alpha,
        gamma=args.focal_gamma,
        focal_weight=args.focal_weight,
        class_weights={},  # 多标签不需要类别权重
        train_mode='multi',  # 固定为多标签模式
        multilabel_weight=1.0
    )
    
    # 训练循环
    best_score = 0
    history = {
        'train_loss': [],
        'val_scores': []
    }
    
    logger.info("最佳模型评判标准: 多标签平均")
    
    for epoch in range(1, args.epochs + 1):
        logger.info(f"\n{'='*50}")
        logger.info(f"Epoch {epoch}/{args.epochs}")
        logger.info(f"{'='*50}")
        
        # 训练
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, epoch
        )
        logger.info(f"Train Loss: {train_loss:.4f}")
        history['train_loss'].append(train_loss)
        
        # 评估(只评估多标签任务)
        thresholds = {
            'weak': args.threshold_weak,
            'resist': args.threshold_resist
        }
        val_scores = evaluate(model, val_loader, val_dataset, device, args.threshold, thresholds,
                            use_dynamic=args.use_dynamic, margin=args.margin)
        logger.info("Validation Scores (Multi-label Only):")
        for key in MULTI_LABEL_TASKS:
            logger.info(f"  {key}: {val_scores[key]:.2f}")
        logger.info(f"  Average: {val_scores['average']:.2f}")
        history['val_scores'].append(val_scores)
        
        # 使用多标签平均分选择最佳模型
        metric_score = val_scores['average']
        
        # 保存最佳模型
        if metric_score > best_score:
            best_score = metric_score
            logger.info(f"New best score (多标签平均): {best_score:.2f}")
            
            # 保存模型
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_score': best_score,
                'val_scores': val_scores,
                'train_mode': 'multi',
                'metric_name': '多标签平均',
                'args': vars(args)
            }
            torch.save(checkpoint, output_dir / 'best_model.pt')
            logger.info(f"Model saved to {output_dir / 'best_model.pt'}")
        
        # 定期保存检查点
        if epoch % args.save_every == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_score': best_score,
                'val_scores': val_scores,
                'args': vars(args)
            }
            torch.save(checkpoint, output_dir / f'checkpoint_epoch_{epoch}.pt')
    
    # 保存训练历史
    with open(output_dir / 'history.json', 'w') as f:
        history_serializable = {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_scores': [
                {k: float(v) for k, v in scores.items()}
                for scores in history['val_scores']
            ],
            'train_mode': 'multi',
            'metric_name': '多标签平均',
            'best_score': float(best_score),
            'tasks': MULTI_LABEL_TASKS
        }
        json.dump(history_serializable, f, indent=2)
    
    logger.info(f"\nTraining completed! Best 多标签平均: {best_score:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Multi-Label Tasks Only')
    
    # 数据参数
    parser.add_argument('--train_data', type=str, default='data/train/rnd.json',
                        help='Path to training data')
    parser.add_argument('--val_data', type=str, default='data/val/rnd.json',
                        help='Path to validation data')
    
    # 模型参数
    parser.add_argument('--model_name', type=str, default='allenai/longformer-base-4096',
                        help='Pretrained model name (推荐: microsoft/deberta-v3-large, allenai/longformer-base-4096)')
    parser.add_argument('--max_length', type=int, default=1024,
                        help='Maximum sequence length (deberta: 512, longformer: 1024+)')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--warmup_ratio', type=float, default=0.15,
                        help='Warmup ratio')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Default prediction threshold')
    
    # 多标签属性的特定阈值
    parser.add_argument('--threshold_weak', type=float, default=0.4,
                        help='Threshold for weak attribute')
    parser.add_argument('--threshold_resist', type=float, default=0.4,
                        help='Threshold for resist attribute')
    
    # 动态方法参数
    parser.add_argument('--use_dynamic', type=bool, default=True,
                        help='Use dynamic probability margin method')
    parser.add_argument('--margin', type=float, default=0.15,
                        help='Probability margin for dynamic method')
    
    # 损失函数参数
    parser.add_argument('--focal_alpha', type=float, default=0.25,
                        help='Focal loss alpha')
    parser.add_argument('--focal_gamma', type=float, default=2.5,
                        help='Focal loss gamma')
    parser.add_argument('--focal_weight', type=float, default=0.6,
                        help='Weight for focal loss')
    
    # 其他参数
    parser.add_argument('--output_dir', type=str, default='./checkpoints_multi',
                        help='Output directory')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for dataloader')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    main(args)

