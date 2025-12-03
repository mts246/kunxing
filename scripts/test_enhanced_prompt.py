"""
测试增强的结构化 prompt 的效果
"""

from dataset_v2 import MonsterDatasetV2
from transformers import AutoTokenizer
import numpy as np

def test_prompt_enhancement():
    print("=" * 70)
    print("测试增强的结构化 Prompt")
    print("=" * 70)
    print()
    
    # 加载 tokenizer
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
    
    # 分析前5个样本的 prompt
    print("=" * 70)
    print("Prompt 结构分析（前5个样本）")
    print("=" * 70)
    print()
    
    prompt_lengths = []
    text_lengths = []
    
    for i in range(min(5, len(dataset))):
        # 获取样本
        item = dataset[i]
        
        # 重建 prompt 查看完整内容
        sample = dataset.samples[i]
        prompt = f"""Analyze monster attributes from the description.

Monster: {sample['monster_name']}

Description:
{sample['text']}

Predict these attributes:
• Weaknesses (can be multiple): Fire, Ice, Poison, Blunt, Lightning
• Resistances (can be multiple): Fire, Ice, Poison, Blunt, Lightning
• Special Effect (0-1 element): Fire, Ice, Poison, Blunt, Lightning
• Best Attack Speed (choose one): Fast, Normal, Slow
• Slow Effect Resistance (choose one): Resist, Normal, Weak
• Occurrence Pattern (choose one): Single, Double, Triple, Sparse, Dense

Attributes:"""
        
        # 计算长度
        encoding = tokenizer(prompt, return_tensors='pt', truncation=False)
        actual_tokens = encoding['input_ids'].shape[1]
        
        prompt_overhead = len("Analyze monster attributes from the description.\n\nMonster: \n\nDescription:\n\n\nPredict these attributes:\n• Weaknesses (can be multiple): Fire, Ice, Poison, Blunt, Lightning\n• Resistances (can be multiple): Fire, Ice, Poison, Blunt, Lightning\n• Special Effect (0-1 element): Fire, Ice, Poison, Blunt, Lightning\n• Best Attack Speed (choose one): Fast, Normal, Slow\n• Slow Effect Resistance (choose one): Resist, Normal, Weak\n• Occurrence Pattern (choose one): Single, Double, Triple, Sparse, Dense\n\nAttributes:")
        
        prompt_lengths.append(actual_tokens)
        text_lengths.append(len(sample['text']))
        
        print(f"样本 {i}:")
        print(f"  怪物: {sample['monster_name']}")
        print(f"  文本长度: {len(sample['text'])} 字符")
        print(f"  总 Token 数: {actual_tokens}")
        print(f"  Prompt 开销: ~100 tokens")
        print(f"  有效文本 tokens: ~{actual_tokens - 100}")
        
        # 显示 prompt 的前200字符
        print(f"  Prompt 前段:")
        print(f"    {prompt[:150]}...")
        print()
    
    # 统计
    print("=" * 70)
    print("统计结果")
    print("=" * 70)
    print()
    
    avg_tokens = np.mean(prompt_lengths)
    max_tokens = np.max(prompt_lengths)
    
    print(f"平均 Token 数: {avg_tokens:.0f}")
    print(f"最大 Token 数: {max_tokens}")
    print(f"Token 超出 1024 的样本: {sum(1 for t in prompt_lengths if t > 1024)}/{len(prompt_lengths)}")
    print()
    
    # 对比原始 prompt
    print("=" * 70)
    print("对比原始 Prompt")
    print("=" * 70)
    print()
    
    print("原始 Prompt (简单版):")
    print('  "Monster: {name}\\n\\n{text}\\n\\nAttributes:"')
    print("  开销: ~10 tokens")
    print()
    
    print("增强 Prompt (结构化版):")
    print('  "Analyze monster attributes...\\n• Weaknesses...\\n• Resistances..."')
    print("  开销: ~100 tokens")
    print()
    
    print("增加的 token 开销: ~90 tokens")
    print(f"对于平均 {avg_tokens:.0f} tokens 的样本，增加约 {90/avg_tokens*100:.1f}%")
    print()
    
    # 评估影响
    print("=" * 70)
    print("影响评估")
    print("=" * 70)
    print()
    
    if avg_tokens < 900:
        print("✅ 优秀: 平均 token 数远低于 1024，有足够空间")
        print("   建议: 可以继续使用 max_length=1024")
    elif avg_tokens < 1024:
        print("✓ 良好: 平均 token 数在 1024 以内")
        print("   建议: 继续使用 max_length=1024")
    else:
        print("⚠️  警告: 平均 token 数超过 1024")
        print("   建议: 增加 max_length 到 1280 或 1536")
    
    print()
    
    # 预期效果
    print("=" * 70)
    print("预期效果")
    print("=" * 70)
    print()
    
    print("增强 Prompt 的优势:")
    print("  1. ✅ 明确告诉模型每个属性的含义")
    print("  2. ✅ 强调多标签 vs 单标签的区别")
    print("  3. ✅ 提供所有可选值列表")
    print("  4. ✅ 引导模型更好地理解任务")
    print()
    
    print("预期性能提升:")
    print("  • Weaknesses: 26 → 30-35 (↑4-9)")
    print("  • Resistances: 26 → 30-35 (↑4-9)")
    print("  • Special Effect: 15 → 20-25 (↑5-10)")
    print("  • 平均分: 52 → 55-58 (↑3-6)")
    print()
    
    print("=" * 70)
    print("下一步")
    print("=" * 70)
    print()
    
    print("1. 当前训练已经进行到 Epoch 14/15")
    print("2. 建议等当前训练完成后，使用新 prompt 重新训练")
    print("3. 或者现在停止训练，立即使用新 prompt 重新开始")
    print()
    
    print("立即重训练命令:")
    print("  pkill -f 'python train.py'")
    print("  ./train_optimized.sh")
    print()

if __name__ == '__main__':
    try:
        test_prompt_enhancement()
    except FileNotFoundError as e:
        print(f"❌ 错误: {e}")
        print()
        print("请确保以下文件存在:")
        print("  - data/train/rnd.json")
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

