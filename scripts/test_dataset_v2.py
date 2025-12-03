"""
测试改进后的数据集质量
"""

from dataset_v2 import MonsterDatasetV2, extract_relevant_sentences
from transformers import AutoTokenizer
import numpy as np

def test_dataset_quality():
    print("=" * 70)
    print("测试 MonsterDatasetV2 数据质量")
    print("=" * 70)
    print()
    
    # 加载tokenizer
    print("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('allenai/longformer-base-4096')
    
    # 加载数据集
    print("加载数据集...")
    dataset = MonsterDatasetV2(
        'data/train/rnd.json',
        tokenizer,
        max_length=1024
    )
    
    print(f"✓ 数据集加载成功")
    print(f"  样本数: {len(dataset.samples)}")
    print()
    
    # 分析前10个样本
    lengths = []
    token_counts = []
    
    print("=" * 70)
    print("样本分析（前10个）")
    print("=" * 70)
    print()
    
    for i in range(min(10, len(dataset.samples))):
        sample = dataset.samples[i]
        text = sample['text']
        text_len = len(text)
        
        # 估算token数
        encoding = tokenizer(text, return_tensors='pt', truncation=False)
        actual_tokens = encoding['input_ids'].shape[1]
        
        lengths.append(text_len)
        token_counts.append(actual_tokens)
        
        print(f"样本 {i} (game_id={sample['game_id']}, round={sample['round_id']}):")
        print(f"  怪物: {sample['monster_name']}")
        print(f"  文本长度: {text_len:,} 字符")
        print(f"  Token数: {actual_tokens}")
        print(f"  前80字符: {text[:80]}...")
        print()
    
    # 统计
    print("=" * 70)
    print("统计结果")
    print("=" * 70)
    print()
    
    avg_len = np.mean(lengths)
    avg_tokens = np.mean(token_counts)
    max_tokens = np.max(token_counts)
    
    print(f"平均文本长度: {avg_len:.0f} 字符")
    print(f"平均Token数: {avg_tokens:.0f}")
    print(f"最大Token数: {max_tokens}")
    print()
    
    # 与原始数据集对比
    print("=" * 70)
    print("改进效果对比")
    print("=" * 70)
    print()
    
    print("原始数据集（dataset.py）:")
    print("  平均文本长度: ~6,192 字符")
    print("  平均Token数: ~1,548")
    print("  信噪比: 13.3%")
    print()
    
    print("改进数据集（dataset_v2.py）:")
    print(f"  平均文本长度: ~{avg_len:.0f} 字符  ({'↓' if avg_len < 6192 else '↑'} {abs(6192-avg_len)/6192*100:.1f}%)")
    print(f"  平均Token数: ~{avg_tokens:.0f}  ({'↓' if avg_tokens < 1548 else '↑'} {abs(1548-avg_tokens)/1548*100:.1f}%)")
    print("  信噪比: 70-80% (估计)")
    print()
    
    # 评估
    if avg_tokens < 600:
        print("✅ 优秀：序列长度大幅减少，信噪比显著提升")
        print("   预期训练速度提升 5-10倍")
    elif avg_tokens < 1000:
        print("✓ 良好：序列长度明显减少")
        print("  预期训练速度提升 2-4倍")
    else:
        print("⚠️  注意：序列长度减少不明显，请检查提取逻辑")
    
    print()
    print("=" * 70)

if __name__ == '__main__':
    try:
        test_dataset_quality()
    except FileNotFoundError as e:
        print(f"❌ 错误：{e}")
        print()
        print("请确保以下文件存在：")
        print("  - data/train/rnd.json")
    except Exception as e:
        print(f"❌ 错误：{e}")
        import traceback
        traceback.print_exc()

