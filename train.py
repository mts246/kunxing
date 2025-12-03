"""
训练脚本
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

from dataset_v2 import MonsterDatasetV2 as MonsterDataset, evaluate_prediction
from model import MonsterAttributePredictor, CombinedLoss, HybridLoss

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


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
        
        # 计算损失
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
    """评估模型"""
    model.eval()
    all_scores = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            # 预测
            probs = model.predict(input_ids, attention_mask, threshold)
            probs = probs.cpu()
            
            # 解码预测
            for i in range(len(probs)):
                pred_label = dataset.decode_prediction(
                    probs[i], threshold, thresholds, 
                    use_dynamic=use_dynamic, margin=margin
                )
                true_label = {
                    key: batch['labels'][i]
                    for key in dataset.label_keys
                }
                
                # 重建true_label字典
                offset = 0
                true_label_dict = {}
                for key in dataset.label_keys:
                    mapping = dataset.label_mappings[key]
                    num_classes = len(mapping)
                    
                    label_vector = batch['labels'][i][offset:offset + num_classes]
                    selected = [mapping[j] for j in range(num_classes) if label_vector[j] > 0.5]
                    true_label_dict[key] = selected
                    
                    offset += num_classes
                
                # 计算得分
                scores = evaluate_prediction(pred_label, true_label_dict)
                all_scores.append(scores)
    
    # 计算平均得分
    avg_scores = {}
    for key in all_scores[0].keys():
        avg_scores[key] = np.mean([s[key] for s in all_scores])
    
    return avg_scores


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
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
    
    # 计算类别权重（基于训练集分布，归一化使平均权重=1）
    logger.info("Computing normalized class weights for single-label attributes...")
    class_weights = {}
    
    # best_atk_spd: Fast (19.03%), Normal (61.33%), Slow (19.63%)
    # 原始权重: [5.254, 1.630, 5.093]
    # 归一化后: 权重 * num_classes / sum(权重)
    class_weights['best_atk_spd'] = torch.tensor(
        #[1.316, 0.408, 1.276],  # [Fast, Normal, Slow] (归一化)
        [5.254, 1.630, 5.093],  # [Fast, Normal, Slow] (原始)
        dtype=torch.float32, device=device
    )
    
    # slow_eff: Resist (21.03%), Normal (58.83%), Weak (20.13%)
    # 原始权重: [4.754, 1.700, 4.967]
    class_weights['slow_eff'] = torch.tensor(
        #[1.249, 0.447, 1.305],  # [Resist, Normal, Weak] (归一化)
        [4.754, 1.700, 4.967],  # [Resist, Normal, Weak] (原始)
        dtype=torch.float32, device=device
    )
    
    # occurrence: Single (40.80%), Double (13.00%), Triple (14.73%), Sparse (14.17%), Dense (17.30%)
    # 原始权重: [2.451, 7.692, 6.787, 7.059, 5.780]
    class_weights['occurrence'] = torch.tensor(
        #[0.412, 1.292, 1.140, 1.186, 0.971],  # [Single, Double, Triple, Sparse, Dense] (归一化)
        [2.451, 7.692, 6.787, 7.059, 5.780],  # [Single, Double, Triple, Sparse, Dense] (原始)
        dtype=torch.float32, device=device
    )
    
    # 创建损失函数：使用混合损失（单标签用CrossEntropy+权重，多标签用BCE+Focal）
    train_mode_desc = {
        'all': '全部任务',
        'single': '仅单标签任务 (best_atk_spd, slow_eff, occurrence)',
        'multi': '仅多标签任务 (weak, resist, special_eff)'
    }
    logger.info(f"Using HybridLoss: CrossEntropy for single-label, BCE+Focal for multi-label")
    logger.info(f"Training mode: {args.train_mode} ({train_mode_desc[args.train_mode]})")
    if args.multilabel_weight != 1.0:
        logger.info(f"Multi-label weight multiplier: {args.multilabel_weight}x")
    
    criterion = HybridLoss(
        num_labels_per_attr=train_dataset.num_labels_per_attr,
        alpha=args.focal_alpha,
        gamma=args.focal_gamma,
        focal_weight=args.focal_weight,
        class_weights=class_weights,
        train_mode=args.train_mode,
        multilabel_weight=args.multilabel_weight
    )
    
    # 训练循环
    best_score = 0
    history = {
        'train_loss': [],
        'val_scores': []
    }
    
    # 确定评判标准
    if args.train_mode == 'single':
        metric_name = "单标签平均"
    elif args.train_mode == 'multi':
        metric_name = "多标签平均"
    else:
        metric_name = "总平均"
    
    logger.info(f"最佳模型评判标准: {metric_name}")
    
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
        
        # 评估（使用属性特定阈值）
        thresholds = {
            'weak': args.threshold_weak,
            'resist': args.threshold_resist,
            'special_eff': args.threshold_special
        }
        val_scores = evaluate(model, val_loader, val_dataset, device, args.threshold, thresholds,
                            use_dynamic=args.use_dynamic, margin=args.margin)
        logger.info("Validation Scores:")
        for key, score in val_scores.items():
            logger.info(f"  {key}: {score:.2f}")
        history['val_scores'].append(val_scores)
        
        # 根据训练模式选择评判标准
        if args.train_mode == 'single':
            # 仅训练单标签：只看单标签任务的平均分
            single_label_keys = ['best_atk_spd', 'slow_eff', 'occurrence']
            metric_score = np.mean([val_scores[k] for k in single_label_keys])
        elif args.train_mode == 'multi':
            # 仅训练多标签：只看多标签任务的平均分
            multi_label_keys = ['weak', 'resist', 'special_eff']
            metric_score = np.mean([val_scores[k] for k in multi_label_keys])
        else:
            # 训练所有任务：看总平均分
            metric_score = val_scores['average']
        
        # 保存最佳模型
        if metric_score > best_score:
            best_score = metric_score
            logger.info(f"New best score ({metric_name}): {best_score:.2f}")
            
            # 保存模型
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_score': best_score,
                'val_scores': val_scores,
                'train_mode': args.train_mode,
                'metric_name': metric_name,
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
        # 转换numpy类型为python原生类型
        history_serializable = {
            'train_loss': [float(x) for x in history['train_loss']],
            'val_scores': [
                {k: float(v) for k, v in scores.items()}
                for scores in history['val_scores']
            ],
            'train_mode': args.train_mode,
            'metric_name': metric_name,
            'best_score': float(best_score)
        }
        json.dump(history_serializable, f, indent=2)
    
    logger.info(f"\nTraining completed! Best {metric_name}: {best_score:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Monster Attribute Predictor')
    
    # 数据参数
    parser.add_argument('--train_data', type=str, default='/home/cervol/infer/data/train/rnd.json',
                        help='Path to training data')
    parser.add_argument('--val_data', type=str, default='/home/cervol/infer/data/val/rnd.json',
                        help='Path to validation data')
    
    # 模型参数
    parser.add_argument('--model_name', type=str, default='allenai/longformer-base-4096',
                        help='Pretrained model name (推荐longformer用于长文本)')
    parser.add_argument('--max_length', type=int, default=4096,
                        help='Maximum sequence length')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Warmup ratio')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Default prediction threshold')
    
    # 多标签属性的特定阈值（仅在use_dynamic=False时使用）
    parser.add_argument('--threshold_weak', type=float, default=0.4,
                        help='Threshold for weak attribute (建议0.3-0.5)')
    parser.add_argument('--threshold_resist', type=float, default=0.4,
                        help='Threshold for resist attribute (建议0.3-0.5)')
    parser.add_argument('--threshold_special', type=float, default=0.6,
                        help='Threshold for special_eff attribute (建议0.6-0.8，因为经常为空)')
    
    # 动态方法参数
    parser.add_argument('--use_dynamic', type=bool, default=True,
                        help='Use dynamic probability margin method (recommended)')
    parser.add_argument('--margin', type=float, default=0.15,
                        help='Probability margin for dynamic method (default 0.15)')
    
    # 损失函数参数
    parser.add_argument('--focal_alpha', type=float, default=0.25,
                        help='Focal loss alpha')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma')
    parser.add_argument('--focal_weight', type=float, default=0.5,
                        help='Weight for focal loss')
    
    # 任务选择参数
    parser.add_argument('--train_mode', type=str, default='all',
                        choices=['all', 'single', 'multi'],
                        help='Training mode: all (全部任务), single (仅单标签), multi (仅多标签)')
    parser.add_argument('--multilabel_weight', type=float, default=1.0,
                        help='Weight multiplier for multi-label tasks (建议1.0-2.0)')
    
    # 其他参数
    parser.add_argument('--output_dir', type=str, default='./checkpoints',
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

