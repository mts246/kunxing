"""
分析单个描述（不累积）的长度
"""

import json
import numpy as np
from transformers import AutoTokenizer

def analyze_single_descriptions(data_path, tokenizer):
    """分析单个描述的长度"""
    print(f"\n分析数据: {data_path}")
    print("=" * 70)
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    lengths = []
    round_lengths = {0: [], 1: [], 2: []}
    
    for item in data:
        round_id = item['round_id']
        description = item['description']
        monster_name = item['monster_name']
        
        # 构建提示（只包含当前轮的描述，不累积）
        prompt = f"Monster Name: {monster_name}\n\nDescription:\n{description}\n\nPredict the monster's attributes:"
        
        # 计算token长度
        tokens = tokenizer.encode(prompt, add_special_tokens=True)
        length = len(tokens)
        
        lengths.append(length)
        round_lengths[round_id].append(length)
    
    # 统计信息
    lengths = np.array(lengths)
    
    print(f"\n总体统计（单个描述，不累积）:")
    print(f"  样本数: {len(lengths)}")
    print(f"  平均长度: {lengths.mean():.0f} tokens")
    print(f"  最小长度: {lengths.min()} tokens")
    print(f"  最大长度: {lengths.max()} tokens")
    print(f"  中位数: {np.median(lengths):.0f} tokens")
    print(f"  标准差: {lengths.std():.0f} tokens")
    
    print(f"\n长度分布:")
    percentiles = [50, 75, 90, 95, 99]
    for p in percentiles:
        val = np.percentile(lengths, p)
        print(f"  {p}%分位数: {val:.0f} tokens")
    
    print(f"\n超过512 tokens的样本: {(lengths > 512).sum()} ({(lengths > 512).sum() / len(lengths) * 100:.1f}%)")
    print(f"超过1024 tokens的样本: {(lengths > 1024).sum()} ({(lengths > 1024).sum() / len(lengths) * 100:.1f}%)")
    print(f"超过2048 tokens的样本: {(lengths > 2048).sum()} ({(lengths > 2048).sum() / len(lengths) * 100:.1f}%)")
    
    print(f"\n按轮次统计（单个描述）:")
    for round_id in sorted(round_lengths.keys()):
        round_lens = np.array(round_lengths[round_id])
        print(f"  轮次 {round_id}:")
        print(f"    样本数: {len(round_lens)}")
        print(f"    平均: {round_lens.mean():.0f} tokens")
        print(f"    最小: {round_lens.min()} tokens")
        print(f"    最大: {round_lens.max()} tokens")
        print(f"    中位数: {np.median(round_lens):.0f} tokens")
        print(f"    >512: {(round_lens > 512).sum()} ({(round_lens > 512).sum() / len(round_lens) * 100:.1f}%)")
        print(f"    >1024: {(round_lens > 1024).sum()} ({(round_lens > 1024).sum() / len(round_lens) * 100:.1f}%)")
    
    return lengths


def main():
    print("\n" + "=" * 70)
    print(" " * 15 + "单个描述长度分析（不累积）")
    print("=" * 70)
    
    # 加载tokenizer
    print("\n加载tokenizer: allenai/longformer-base-4096")
    tokenizer = AutoTokenizer.from_pretrained('allenai/longformer-base-4096')
    
    # 分析训练集
    train_lengths = analyze_single_descriptions('/home/cervol/infer/data/train/rnd.json', tokenizer)
    
    # 分析验证集
    val_lengths = analyze_single_descriptions('/home/cervol/infer/data/val/rnd.json', tokenizer)
    
    print("\n" + "=" * 70)
    print(" " * 25 + "对比总结")
    print("=" * 70)
    
    all_lengths = np.concatenate([train_lengths, val_lengths])
    
    print(f"\n单个描述统计:")
    print(f"  平均长度: {all_lengths.mean():.0f} tokens")
    print(f"  最大长度: {all_lengths.max()} tokens")
    print(f"  95%分位数: {np.percentile(all_lengths, 95):.0f} tokens")
    
    print(f"\n关键阈值覆盖率:")
    print(f"  512 tokens: {(all_lengths <= 512).sum() / len(all_lengths) * 100:.1f}%")
    print(f"  1024 tokens: {(all_lengths <= 1024).sum() / len(all_lengths) * 100:.1f}%")
    print(f"  2048 tokens: {(all_lengths <= 2048).sum() / len(all_lengths) * 100:.1f}%")


if __name__ == '__main__':
    main()

