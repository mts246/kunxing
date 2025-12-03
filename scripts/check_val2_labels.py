"""检查val2数据集中weak和resist的分布情况"""

import json
from collections import Counter, defaultdict

def analyze_empty_labels(data_path, dataset_name):
    """分析标签是否为空的情况"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"\n{'='*70}")
    print(f"数据集: {dataset_name}")
    print(f"路径: {data_path}")
    print(f"样本数: {len(data)}")
    print('='*70)
    
    # 统计各属性为空的情况
    empty_stats = defaultdict(int)
    length_stats = defaultdict(list)
    value_stats = defaultdict(lambda: defaultdict(int))
    
    for item in data:
        label = item['label']
        
        for key in ['best_atk_spd', 'weak', 'resist', 'special_eff', 'slow_eff', 'occurrence']:
            values = label.get(key, [])
            length_stats[key].append(len(values))
            
            if len(values) == 0:
                empty_stats[key] += 1
            
            # 统计具体值的分布
            for v in values:
                value_stats[key][v] += 1
    
    # 打印统计结果
    print("\n各属性为空的情况:")
    print("-" * 70)
    print(f"{'属性':<20} {'为空次数':<15} {'为空比例':<15} {'长度分布'}")
    print("-" * 70)
    
    for key in ['best_atk_spd', 'weak', 'resist', 'special_eff', 'slow_eff', 'occurrence']:
        empty_count = empty_stats[key]
        empty_ratio = empty_count / len(data) * 100
        lengths = length_stats[key]
        length_counter = Counter(lengths)
        length_dist = dict(sorted(length_counter.items()))
        
        status = "✅" if empty_count == 0 else "⚠️"
        print(f"{key:<20} {empty_count:<15} {empty_ratio:<14.2f}% {length_dist} {status}")
    
    # 详细分析weak和resist
    print("\n" + "=" * 70)
    print("详细分析 weak 和 resist:")
    print("=" * 70)
    
    for key in ['weak', 'resist']:
        print(f"\n{key.upper()}:")
        print("-" * 70)
        
        empty_samples = []
        lengths = length_stats[key]
        
        for i, item in enumerate(data):
            values = item['label'].get(key, [])
            if len(values) == 0:
                empty_samples.append({
                    'index': i,
                    'monster': item['monster_name'],
                    'game_id': item.get('game_id'),
                    'round_id': item.get('round_id')
                })
        
        if empty_samples:
            print(f"⚠️  找到 {len(empty_samples)} 个为空的样本 ({len(empty_samples)/len(data)*100:.2f}%):")
            for sample in empty_samples[:10]:  # 只显示前10个
                print(f"  - 样本{sample['index']}: {sample['monster']} (game={sample['game_id']}, round={sample['round_id']})")
            if len(empty_samples) > 10:
                print(f"  ... 还有 {len(empty_samples) - 10} 个")
        else:
            print(f"✅ 没有为空的样本！{key}在所有样本中都有值")
        
        # 长度分布
        length_counter = Counter(lengths)
        print(f"\n长度分布:")
        for length, count in sorted(length_counter.items()):
            ratio = count / len(data) * 100
            bar = "█" * int(ratio / 2)
            print(f"  长度={length}: {count:4d} 个样本 ({ratio:5.2f}%) {bar}")
        
        # 值分布
        print(f"\n值分布:")
        for value, count in sorted(value_stats[key].items(), key=lambda x: x[1], reverse=True):
            ratio = count / len(data) * 100
            bar = "█" * int(ratio / 2)
            print(f"  {value:<12}: {count:4d} 次 ({ratio:5.2f}%) {bar}")
    
    # 检查special_eff
    print("\n" + "=" * 70)
    print("详细分析 special_eff:")
    print("=" * 70)
    
    special_empty = []
    for i, item in enumerate(data):
        values = item['label'].get('special_eff', [])
        if len(values) == 0:
            special_empty.append(item['monster_name'])
    
    empty_ratio = len(special_empty) / len(data) * 100
    print(f"special_eff为空的样本: {len(special_empty)} / {len(data)} ({empty_ratio:.2f}%)")
    
    if special_empty:
        bar = "█" * int(empty_ratio / 2)
        print(f"✅ special_eff可以为空 ({empty_ratio:.1f}%) {bar}")
    
    # 值分布
    print(f"\n值分布:")
    for value, count in sorted(value_stats['special_eff'].items(), key=lambda x: x[1], reverse=True):
        ratio = count / len(data) * 100
        bar = "█" * int(ratio / 2)
        print(f"  {value:<12}: {count:4d} 次 ({ratio:5.2f}%) {bar}")
    
    return {
        'dataset_name': dataset_name,
        'total_samples': len(data),
        'empty_stats': dict(empty_stats),
        'length_stats': {k: dict(Counter(v)) for k, v in length_stats.items()},
        'value_stats': {k: dict(v) for k, v in value_stats.items()}
    }


def compare_datasets(stats_list):
    """比较多个数据集的统计信息"""
    print("\n" + "=" * 70)
    print("数据集对比总结:")
    print("=" * 70)
    
    print(f"\n{'数据集':<15} {'样本数':<10} {'weak为空':<12} {'resist为空':<12} {'special_eff为空'}")
    print("-" * 70)
    
    for stats in stats_list:
        name = stats['dataset_name']
        total = stats['total_samples']
        weak_empty = stats['empty_stats'].get('weak', 0)
        resist_empty = stats['empty_stats'].get('resist', 0)
        special_empty = stats['empty_stats'].get('special_eff', 0)
        
        weak_ratio = weak_empty / total * 100
        resist_ratio = resist_empty / total * 100
        special_ratio = special_empty / total * 100
        
        weak_str = f"{weak_empty} ({weak_ratio:.1f}%)"
        resist_str = f"{resist_empty} ({resist_ratio:.1f}%)"
        special_str = f"{special_empty} ({special_ratio:.1f}%)"
        
        print(f"{name:<15} {total:<10} {weak_str:<12} {resist_str:<12} {special_str}")
    
    print("\n" + "=" * 70)
    print("关键发现:")
    print("=" * 70)
    
    all_weak_zero = all(stats['empty_stats'].get('weak', 0) == 0 for stats in stats_list)
    all_resist_zero = all(stats['empty_stats'].get('resist', 0) == 0 for stats in stats_list)
    
    if all_weak_zero:
        print("✅ weak在所有数据集中都不为空")
    else:
        print("⚠️  weak在某些数据集中可能为空")
    
    if all_resist_zero:
        print("✅ resist在所有数据集中都不为空")
    else:
        print("⚠️  resist在某些数据集中可能为空")
    
    special_ratios = [stats['empty_stats'].get('special_eff', 0) / stats['total_samples'] * 100 
                     for stats in stats_list]
    avg_special_ratio = sum(special_ratios) / len(special_ratios)
    print(f"✅ special_eff平均有 {avg_special_ratio:.1f}% 的样本为空")


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print(" " * 15 + "分析val2数据集标签分布")
    print("=" * 70)
    
    stats_list = []
    
    # 分析训练集
    print("\n[1] 训练集 (train)")
    stats_list.append(analyze_empty_labels(
        '/home/cervol/infer/data/train/rnd.json',
        'train'
    ))
    
    # 分析验证集
    print("\n\n[2] 验证集 (val)")
    stats_list.append(analyze_empty_labels(
        '/home/cervol/infer/data/val/rnd.json',
        'val'
    ))
    
    # 分析val2
    print("\n\n[3] 测试集 (val2)")
    stats_list.append(analyze_empty_labels(
        '/home/cervol/infer/data/val2/rnd.json',
        'val2'
    ))
    
    # 对比
    compare_datasets(stats_list)
    
    print("\n" + "=" * 70)
    print(" " * 25 + "分析完成")
    print("=" * 70)

