"""
分析数据集中文本长度分布
"""

import json
import numpy as np
from transformers import AutoTokenizer
from collections import defaultdict

def analyze_lengths(data_path, tokenizer):
    """分析文本长度"""
    print(f"\n分析数据: {data_path}")
    print("=" * 70)
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 按游戏组织数据，模拟文本累积
    game_descriptions = defaultdict(list)
    lengths = []
    round_lengths = defaultdict(list)
    
    for item in data:
        game_id = item['game_id']
        round_id = item['round_id']
        description = item['description']
        monster_name = item['monster_name']
        
        # 累积文本
        accumulated_text = "\n\n".join(game_descriptions[game_id] + [description])
        
        # 构建完整提示
        prompt = f"Monster Name: {monster_name}\n\nDescription:\n{accumulated_text}\n\nPredict the monster's attributes:"
        
        # 计算token长度
        tokens = tokenizer.encode(prompt, add_special_tokens=True)
        length = len(tokens)
        
        lengths.append(length)
        round_lengths[round_id].append(length)
        
        # 添加到历史
        game_descriptions[game_id].append(description)
    
    # 统计信息
    lengths = np.array(lengths)
    
    print(f"\n总体统计:")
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
    
    print(f"\n按轮次统计:")
    for round_id in sorted(round_lengths.keys()):
        round_lens = np.array(round_lengths[round_id])
        print(f"  轮次 {round_id}:")
        print(f"    平均: {round_lens.mean():.0f} tokens")
        print(f"    最大: {round_lens.max()} tokens")
        print(f"    >512: {(round_lens > 512).sum()} ({(round_lens > 512).sum() / len(round_lens) * 100:.1f}%)")
    
    return lengths


def main():
    print("\n" + "=" * 70)
    print(" " * 20 + "文本长度分析")
    print("=" * 70)
    
    # 加载tokenizer
    print("\n加载tokenizer: microsoft/deberta-v3-base")
    tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
    
    # 分析训练集
    train_lengths = analyze_lengths('/home/cervol/infer/data/train/rnd.json', tokenizer)
    
    # 分析验证集
    val_lengths = analyze_lengths('/home/cervol/infer/data/val/rnd.json', tokenizer)
    
    print("\n" + "=" * 70)
    print(" " * 25 + "建议")
    print("=" * 70)
    
    all_lengths = np.concatenate([train_lengths, val_lengths])
    
    if np.percentile(all_lengths, 95) <= 512:
        print("\n✅ 建议使用 max_length=512")
        print("   95%的样本都在512 tokens以内")
    elif np.percentile(all_lengths, 95) <= 1024:
        print("\n⚠️  建议使用 max_length=1024")
        print("   95%的样本在1024 tokens以内")
        print("   但DeBERTa-v3原生只支持512，可能需要位置编码外推")
    else:
        print("\n⚠️  数据集包含很多长文本")
        print("   建议考虑:")
        print("   1. 使用Longformer (支持4096 tokens)")
        print("   2. 文本分块处理")
        print("   3. 智能截断（保留最相关的部分）")


if __name__ == '__main__':
    main()

