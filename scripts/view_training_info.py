"""
查看训练信息工具
"""

import torch
import json
from pathlib import Path
import argparse


def view_checkpoint(checkpoint_path):
    """查看检查点信息"""
    print("\n" + "="*70)
    print(f"检查点信息: {checkpoint_path}")
    print("="*70)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # 基本信息
    print(f"\n📊 训练进度:")
    print(f"  训练轮次: {checkpoint['epoch']}")
    print(f"  最佳得分: {checkpoint['best_score']:.2f}")
    
    # 验证集得分
    print(f"\n📈 验证集得分:")
    val_scores = checkpoint['val_scores']
    for key, score in val_scores.items():
        print(f"  {key:20s}: {score:.2f}")
    
    # 训练参数
    print(f"\n⚙️  训练配置:")
    args = checkpoint['args']
    
    # 按类别显示
    print(f"\n  模型配置:")
    print(f"    model_name: {args.get('model_name', 'N/A')}")
    print(f"    max_length: {args.get('max_length', 'N/A')}")
    print(f"    dropout: {args.get('dropout', 'N/A')}")
    
    print(f"\n  训练配置:")
    print(f"    batch_size: {args.get('batch_size', 'N/A')}")
    print(f"    epochs: {args.get('epochs', 'N/A')}")
    print(f"    learning_rate: {args.get('learning_rate', 'N/A')}")
    print(f"    weight_decay: {args.get('weight_decay', 'N/A')}")
    print(f"    warmup_ratio: {args.get('warmup_ratio', 'N/A')}")
    
    print(f"\n  损失函数配置:")
    print(f"    focal_alpha: {args.get('focal_alpha', 'N/A')}")
    print(f"    focal_gamma: {args.get('focal_gamma', 'N/A')}")
    print(f"    focal_weight: {args.get('focal_weight', 'N/A')}")
    
    print(f"\n  数据配置:")
    print(f"    train_data: {args.get('train_data', 'N/A')}")
    print(f"    val_data: {args.get('val_data', 'N/A')}")
    print(f"    threshold: {args.get('threshold', 'N/A')}")


def view_history(history_path):
    """查看训练历史"""
    print("\n" + "="*70)
    print(f"训练历史: {history_path}")
    print("="*70)
    
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    train_loss = history['train_loss']
    val_scores = history['val_scores']
    
    print(f"\n📉 训练损失趋势:")
    print(f"  Epoch  | Loss")
    print(f"  -------|--------")
    for i, loss in enumerate(train_loss, 1):
        print(f"  {i:6d} | {loss:.4f}")
    
    print(f"\n📈 验证集得分趋势:")
    print(f"  Epoch  | Average | best_atk | weak  | resist | special | slow  | occur")
    print(f"  -------|---------|----------|-------|--------|---------|-------|-------")
    for i, scores in enumerate(val_scores, 1):
        print(f"  {i:6d} | {scores['average']:7.2f} | "
              f"{scores['best_atk_spd']:8.2f} | "
              f"{scores['weak']:5.2f} | "
              f"{scores['resist']:6.2f} | "
              f"{scores['special_eff']:7.2f} | "
              f"{scores['slow_eff']:5.2f} | "
              f"{scores['occurrence']:5.2f}")
    
    # 统计
    print(f"\n📊 统计信息:")
    avg_scores = [s['average'] for s in val_scores]
    print(f"  初始得分: {avg_scores[0]:.2f}")
    print(f"  最终得分: {avg_scores[-1]:.2f}")
    print(f"  最佳得分: {max(avg_scores):.2f} (Epoch {avg_scores.index(max(avg_scores)) + 1})")
    print(f"  提升幅度: {avg_scores[-1] - avg_scores[0]:+.2f}")
    
    # 各属性最佳得分
    print(f"\n🏆 各属性最佳得分:")
    for attr in ['best_atk_spd', 'weak', 'resist', 'special_eff', 'slow_eff', 'occurrence']:
        attr_scores = [s[attr] for s in val_scores]
        best_score = max(attr_scores)
        best_epoch = attr_scores.index(best_score) + 1
        print(f"  {attr:20s}: {best_score:.2f} (Epoch {best_epoch})")


def compare_checkpoints(checkpoint_dir):
    """比较所有检查点"""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
    
    if not checkpoints:
        print("未找到检查点文件")
        return
    
    print("\n" + "="*70)
    print("所有检查点对比")
    print("="*70)
    
    print(f"\n  文件名{' '*35} | Epoch | Score")
    print(f"  {'-'*42}|-------|-------")
    
    for ckpt_path in checkpoints:
        ckpt = torch.load(ckpt_path, map_location='cpu')
        print(f"  {ckpt_path.name:42s} | {ckpt['epoch']:5d} | {ckpt['best_score']:5.2f}")
    
    # 最佳模型
    if (checkpoint_dir / 'best_model.pt').exists():
        ckpt = torch.load(checkpoint_dir / 'best_model.pt', map_location='cpu')
        print(f"  {'best_model.pt':42s} | {ckpt['epoch']:5d} | {ckpt['best_score']:5.2f} ⭐")


def main():
    parser = argparse.ArgumentParser(description='查看训练信息')
    parser.add_argument('--checkpoint', type=str, help='检查点文件路径')
    parser.add_argument('--history', type=str, help='历史文件路径')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                        help='检查点目录（用于对比所有检查点）')
    parser.add_argument('--compare', action='store_true',
                        help='对比所有检查点')
    
    args = parser.parse_args()
    
    if args.checkpoint:
        view_checkpoint(args.checkpoint)
    elif args.history:
        view_history(args.history)
    elif args.compare:
        compare_checkpoints(args.checkpoint_dir)
    else:
        # 默认行为：显示最佳模型和历史
        checkpoint_dir = Path(args.checkpoint_dir)
        
        # 显示最佳模型
        best_model = checkpoint_dir / 'best_model.pt'
        if best_model.exists():
            view_checkpoint(best_model)
        
        # 显示历史
        history_file = checkpoint_dir / 'history.json'
        if history_file.exists():
            view_history(history_file)
        
        # 对比所有检查点
        print("\n")
        compare_checkpoints(checkpoint_dir)
        
        if not best_model.exists() and not history_file.exists():
            print("未找到训练文件。请先进行训练。")


if __name__ == '__main__':
    main()

