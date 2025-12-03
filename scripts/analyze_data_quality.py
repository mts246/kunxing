"""
分析数据质量：计算信噪比和序列长度统计
"""

import json
import re
from collections import defaultdict
import numpy as np

def split_sentences(text):
    """简单句子分割"""
    return [s.strip() for s in re.split(r'[.!?]\s+', text) if len(s.strip()) > 20]

def analyze_data_quality(data_path):
    """分析数据质量"""
    
    print("=" * 70)
    print("数据质量分析")
    print("=" * 70)
    print()
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 按游戏分组，模拟数据加载过程
    game_descriptions = defaultdict(list)
    
    stats = {
        'total_lengths': [],
        'relevant_ratios': [],
        'relevant_sentence_counts': [],
        'total_sentence_counts': [],
        'accumulated_lengths': []
    }
    
    print(f"总样本数: {len(data)}")
    print()
    
    # 分析几个样本
    for idx, item in enumerate(data[:10]):  # 分析前10个样本
        game_id = item['game_id']
        round_id = item['round_id']
        description = item['description']
        monster_name = item['monster_name']
        
        # 模拟累积文本（当前实现）
        accumulated_text = "\n\n".join(game_descriptions[game_id] + [description])
        
        # 统计
        total_length = len(accumulated_text)
        sentences = split_sentences(accumulated_text)
        
        # 计算相关句子（包含怪物名或属性关键词）
        elements = ['Fire', 'Ice', 'Poison', 'Blunt', 'Lightning']
        relevant_sentences = []
        
        for sent in sentences:
            sent_lower = sent.lower()
            if monster_name.lower() in sent_lower:
                relevant_sentences.append(sent)
            elif any(elem.lower() in sent_lower for elem in elements):
                # 只有当句子可能相关时才算
                if any(kw in sent_lower for kw in ['weak', 'resist', 'effective', 'damage', 'attack']):
                    relevant_sentences.append(sent)
        
        relevant_count = len(relevant_sentences)
        total_count = len(sentences)
        relevant_ratio = relevant_count / total_count if total_count > 0 else 0
        
        stats['total_lengths'].append(total_length)
        stats['relevant_ratios'].append(relevant_ratio)
        stats['relevant_sentence_counts'].append(relevant_count)
        stats['total_sentence_counts'].append(total_count)
        stats['accumulated_lengths'].append(total_length)
        
        print(f"样本 {idx} (game_id={game_id}, round={round_id}):")
        print(f"  怪物名称: {monster_name}")
        print(f"  累积文本长度: {total_length:,} 字符")
        print(f"  总句子数: {total_count}")
        print(f"  相关句子数: {relevant_count}")
        print(f"  信噪比: {relevant_ratio*100:.1f}%")
        print()
        
        # 添加当前描述到历史
        game_descriptions[game_id].append(description)
    
    # 统计所有样本
    print("=" * 70)
    print("整体统计（基于前10个样本）")
    print("=" * 70)
    print()
    
    print(f"平均累积文本长度: {np.mean(stats['total_lengths']):.0f} 字符")
    print(f"最大累积文本长度: {np.max(stats['total_lengths']):,} 字符")
    print(f"最小累积文本长度: {np.min(stats['total_lengths']):,} 字符")
    print()
    
    print(f"平均句子数: {np.mean(stats['total_sentence_counts']):.1f}")
    print(f"平均相关句子数: {np.mean(stats['relevant_sentence_counts']):.1f}")
    print()
    
    avg_ratio = np.mean(stats['relevant_ratios'])
    print(f"平均信噪比: {avg_ratio*100:.1f}%")
    print()
    
    # 估算token数量（英文约4字符=1token）
    avg_tokens = np.mean(stats['total_lengths']) / 4
    print(f"估算平均token数: {avg_tokens:.0f} tokens")
    print()
    
    # 评估
    print("=" * 70)
    print("问题诊断")
    print("=" * 70)
    print()
    
    if avg_ratio < 0.2:
        print("❌ 严重问题：信噪比极低（<20%）")
        print("   - 大量无关文本稀释了关键信息")
        print("   - 模型难以找到关键特征")
        print("   - 收敛速度会非常慢")
    elif avg_ratio < 0.5:
        print("⚠️  中等问题：信噪比较低（20-50%）")
        print("   - 包含较多无关文本")
        print("   - 建议改进预处理")
    else:
        print("✓ 良好：信噪比较高（>50%）")
    print()
    
    if avg_tokens > 2000:
        print("❌ 严重问题：序列过长（>2000 tokens）")
        print("   - 限制了batch size")
        print("   - 训练速度慢")
        print("   - 显存占用高")
    elif avg_tokens > 1000:
        print("⚠️  中等问题：序列较长（1000-2000 tokens）")
        print("   - 建议优化到1000以下")
    else:
        print("✓ 良好：序列长度合理（<1000 tokens）")
    print()
    
    # 改进建议
    print("=" * 70)
    print("改进建议")
    print("=" * 70)
    print()
    
    if avg_ratio < 0.5:
        print("1. 实施智能句子提取（参考 baseline_old/preprocess_v2.py）：")
        print("   - 只保留包含目标怪物名的句子")
        print("   - 只保留包含属性关键词的句子")
        print("   - 过滤无关的其他怪物描述")
        print()
        
        potential_reduction = 1 / avg_ratio if avg_ratio > 0 else 10
        print(f"   预期改进：序列长度减少到原来的 1/{potential_reduction:.1f}")
        print(f"              信噪比提升到 70-80%")
        print()
    
    if avg_tokens > 1000:
        print("2. 调整序列长度参数：")
        new_max_length = min(1024, int(avg_tokens * 1.2))
        print(f"   --max_length {new_max_length}")
        print()
        
        # 估算可以增加的batch size
        current_batch = 4
        new_batch = int(current_batch * (4096 / new_max_length))
        print(f"3. 增加 Batch Size：")
        print(f"   --batch_size {new_batch} （当前为 {current_batch}）")
        print()
    
    print("=" * 70)

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = '/home/cervol/infer/data/train/rnd.json'
    
    print(f"分析数据: {data_path}")
    print()
    
    try:
        analyze_data_quality(data_path)
    except FileNotFoundError:
        print(f"错误：文件不存在: {data_path}")
        print()
        print("用法: python analyze_data_quality.py [data_path]")
        print("默认: /home/cervol/infer/data/train/rnd.json")

