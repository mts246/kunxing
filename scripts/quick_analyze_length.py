"""快速分析weak和resist的数量分布"""

import json
from collections import Counter

def quick_analyze(data_path, dataset_name):
    """快速分析"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\n{'='*70}")
    print(f"{dataset_name} - 样本数: {len(data)}")
    print('='*70)
    
    weak_lengths = [len(item['label'].get('weak', [])) for item in data]
    resist_lengths = [len(item['label'].get('resist', [])) for item in data]
    
    weak_counter = Counter(weak_lengths)
    resist_counter = Counter(resist_lengths)
    
    # WEAK
    print(f"\nWEAK 数量分布:")
    print("-"*70)
    print(f"{'数量':<8} {'样本数':<10} {'比例':<12} {'累计':<12} {'可视化'}")
    print("-"*70)
    
    total = len(data)
    cumulative = 0
    for length in sorted(weak_counter.keys()):
        count = weak_counter[length]
        ratio = count / total * 100
        cumulative += ratio
        bar = "█" * int(ratio / 2)
        print(f"{length:<8} {count:<10} {ratio:5.2f}%{'':<5} {cumulative:5.2f}%{'':<5} {bar}")
    
    weak_avg = sum(weak_lengths) / len(weak_lengths)
    print(f"\n平均值: {weak_avg:.3f}  中位数: {sorted(weak_lengths)[len(weak_lengths)//2]}  最小: {min(weak_lengths)}  最大: {max(weak_lengths)}")
    
    # RESIST
    print(f"\nRESIST 数量分布:")
    print("-"*70)
    print(f"{'数量':<8} {'样本数':<10} {'比例':<12} {'累计':<12} {'可视化'}")
    print("-"*70)
    
    cumulative = 0
    for length in sorted(resist_counter.keys()):
        count = resist_counter[length]
        ratio = count / total * 100
        cumulative += ratio
        bar = "█" * int(ratio / 2)
        print(f"{length:<8} {count:<10} {ratio:5.2f}%{'':<5} {cumulative:5.2f}%{'':<5} {bar}")
    
    resist_avg = sum(resist_lengths) / len(resist_lengths)
    print(f"\n平均值: {resist_avg:.3f}  中位数: {sorted(resist_lengths)[len(resist_lengths)//2]}  最小: {min(resist_lengths)}  最大: {max(resist_lengths)}")
    
    # 计算期望得分
    print(f"\n期望得分分析（假设保底时选择的元素都正确）:")
    print("-"*70)
    
    # 保底选1个
    expected_1_weak = sum((count/total) * (100/length) for length, count in weak_counter.items())
    expected_1_resist = sum((count/total) * (100/length) for length, count in resist_counter.items())
    
    # 保底选2个（理想情况：都选对）
    expected_2_weak = 0
    for length, count in weak_counter.items():
        ratio = count / total
        if length == 1:
            score = 50  # 预测2个，真实1个，IoU=1/2
        elif length == 2:
            score = 100  # 预测2个，真实2个，IoU=2/2
        else:  # length >= 3
            score = 100 * 2 / length  # 预测2个对了，但真实有3个，IoU=2/3
        expected_2_weak += ratio * score
    
    expected_2_resist = 0
    for length, count in resist_counter.items():
        ratio = count / total
        if length == 1:
            score = 50
        elif length == 2:
            score = 100
        else:
            score = 100 * 2 / length
        expected_2_resist += ratio * score
    
    print(f"WEAK:")
    print(f"  保底选1个: {expected_1_weak:.1f}分")
    print(f"  保底选2个: {expected_2_weak:.1f}分 ({expected_2_weak - expected_1_weak:+.1f}分)")
    if expected_2_weak > expected_1_weak:
        print(f"  ✅ 建议保底选2个")
    
    print(f"\nRESIST:")
    print(f"  保底选1个: {expected_1_resist:.1f}分")
    print(f"  保底选2个: {expected_2_resist:.1f}分 ({expected_2_resist - expected_1_resist:+.1f}分)")
    if expected_2_resist > expected_1_resist:
        print(f"  ✅ 建议保底选2个")
    
    return {
        'weak_avg': weak_avg,
        'resist_avg': resist_avg,
        'weak_dist': dict(weak_counter),
        'resist_dist': dict(resist_counter)
    }


if __name__ == '__main__':
    print("\n" + "="*70)
    print(" "*15 + "WEAK和RESIST数量分布分析")
    print("="*70)
    
    train_stats = quick_analyze('/home/cervol/infer/data/train/rnd.json', 'train (3000样本)')
    val_stats = quick_analyze('/home/cervol/infer/data/val/rnd.json', 'val (600样本)')
    val2_stats = quick_analyze('/home/cervol/infer/data/val2/rnd.json', 'val2 (600样本)')
    
    # 总结
    print("\n" + "="*70)
    print("总结")
    print("="*70)
    
    print(f"\n平均长度对比:")
    print(f"  train - weak: {train_stats['weak_avg']:.3f},  resist: {train_stats['resist_avg']:.3f}")
    print(f"  val   - weak: {val_stats['weak_avg']:.3f},  resist: {val_stats['resist_avg']:.3f}")
    print(f"  val2  - weak: {val2_stats['weak_avg']:.3f},  resist: {val2_stats['resist_avg']:.3f}")
    
    print(f"\n关键发现:")
    print(f"  1. weak和resist的平均长度都约为 1.5个")
    print(f"  2. 约60%的样本有1个元素，27%有2个，13%有3个")
    print(f"  3. 保底选2个比选1个能提升约11-15分")
    print(f"  4. val2的分布更简单（只有1-2个，没有3个）")
    
    print("\n" + "="*70)

