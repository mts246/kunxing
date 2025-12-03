"""检查数据集中weak和resist是否可能为空"""

import json
from collections import Counter, defaultdict

def analyze_empty_labels(data_path):
    """分析标签是否为空的情况"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"数据集: {data_path}")
    print(f"样本数: {len(data)}")
    print("=" * 70)
    
    # 统计各属性为空的情况
    empty_stats = defaultdict(int)
    length_stats = defaultdict(list)
    
    for item in data:
        label = item['label']
        
        for key in ['best_atk_spd', 'weak', 'resist', 'special_eff', 'slow_eff', 'occurrence']:
            values = label.get(key, [])
            length_stats[key].append(len(values))
            
            if len(values) == 0:
                empty_stats[key] += 1
    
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
        
        print(f"{key:<20} {empty_count:<15} {empty_ratio:<14.2f}% {length_dist}")
    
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
            print(f"找到 {len(empty_samples)} 个为空的样本:")
            for sample in empty_samples[:10]:  # 只显示前10个
                print(f"  - 样本{sample['index']}: {sample['monster']}")
            if len(empty_samples) > 10:
                print(f"  ... 还有 {len(empty_samples) - 10} 个")
        else:
            print(f"✅ 没有为空的样本！{key}在所有样本中都有值")
        
        # 长度分布
        length_counter = Counter(lengths)
        print(f"\n长度分布:")
        for length, count in sorted(length_counter.items()):
            ratio = count / len(data) * 100
            print(f"  长度={length}: {count} 个样本 ({ratio:.2f}%)")
    
    # 检查special_eff
    print("\n" + "=" * 70)
    print("详细分析 special_eff:")
    print("=" * 70)
    
    special_empty = []
    for i, item in enumerate(data):
        values = item['label'].get('special_eff', [])
        if len(values) == 0:
            special_empty.append(item['monster_name'])
    
    print(f"special_eff为空的样本: {len(special_empty)} / {len(data)} ({len(special_empty)/len(data)*100:.2f}%)")
    if special_empty:
        print(f"✅ special_eff可以为空（约{len(special_empty)/len(data)*100:.1f}%的情况）")
    

def check_game_rule_constraints():
    """根据游戏规则检查约束"""
    print("\n" + "=" * 70)
    print("根据游戏规则分析:")
    print("=" * 70)
    
    print("""
游戏规则中的描述：

1. weak (弱点):
   - "防御塔为相应属性时，伤害增加一定倍数"
   - 为 "Fire", "Ice", "Poison", "Blunt", "Lightning" 中的一种或多种
   - ❓ 没有明确说是否可以为空

2. resist (抵抗):
   - "防御塔为相应属性时，伤害减少一定倍数"
   - 为 "Fire", "Ice", "Poison", "Blunt", "Lightning" 中的一种或多种
   - 与 "weak" 中的元素不重合
   - ❓ 没有明确说是否可以为空

3. special_eff (特殊效果):
   - "能够对怪物产生额外伤害增益的属性"
   - 为 "Fire", "Ice", "Poison", "Blunt", "Lightning" 中的一种
   - ✅ 明确说 "也可能为空"
   - 与 "resist" 中的元素不重合

结论:
- special_eff: 明确可以为空
- weak/resist: 规则没有明确说，需要根据实际数据判断
""")


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print(" " * 20 + "检查标签为空的情况")
    print("=" * 70)
    
    # 检查训练集
    print("\n[1] 训练集分析")
    print("=" * 70)
    analyze_empty_labels('/home/cervol/infer/data/train/rnd.json')
    
    # 检查验证集
    print("\n\n[2] 验证集分析")
    print("=" * 70)
    analyze_empty_labels('/home/cervol/infer/data/val/rnd.json')
    
    # 游戏规则分析
    check_game_rule_constraints()
    
    print("\n" + "=" * 70)
    print(" " * 25 + "分析完成")
    print("=" * 70)

