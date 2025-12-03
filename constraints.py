"""
属性约束处理模块
处理预测结果中的属性间约束关系
"""

from typing import Dict, List
import torch


def apply_constraints(
    pred_label: Dict[str, List[str]],
    pred_probs: Dict[str, torch.Tensor] = None
) -> Dict[str, List[str]]:
    """应用属性间的约束关系
    
    约束规则：
    1. weak与resist不重合
    2. special_eff与resist不重合  
    3. special_eff最多1个元素
    
    Args:
        pred_label: 预测的标签字典
        pred_probs: 各属性的概率（用于决定保留哪个）
        
    Returns:
        constrained_label: 应用约束后的标签字典
    """
    result = pred_label.copy()
    
    # 转换为集合以便操作
    weak_set = set(result.get('weak', []))
    resist_set = set(result.get('resist', []))
    special_set = set(result.get('special_eff', []))
    
    # 约束1: weak与resist不重合
    overlap_weak_resist = weak_set & resist_set
    if overlap_weak_resist:
        if pred_probs is not None:
            # 有概率信息：保留概率更高的那个
            weak_probs = pred_probs.get('weak', None)
            resist_probs = pred_probs.get('resist', None)
            
            if weak_probs is not None and resist_probs is not None:
                element_mapping = ["Fire", "Ice", "Poison", "Blunt", "Lightning"]
                for element in overlap_weak_resist:
                    idx = element_mapping.index(element)
                    # 比较概率，移除较低的
                    if weak_probs[idx] < resist_probs[idx]:
                        weak_set.discard(element)
                    else:
                        resist_set.discard(element)
            else:
                # 没有概率信息：保守策略，都移除
                weak_set -= overlap_weak_resist
                resist_set -= overlap_weak_resist
        else:
            # 没有概率信息：保守策略，都移除
            weak_set -= overlap_weak_resist
            resist_set -= overlap_weak_resist
    
    # 约束2: special_eff与resist不重合
    overlap_special_resist = special_set & resist_set
    if overlap_special_resist:
        # special_eff优先级更低，移除冲突
        special_set -= overlap_special_resist
    
    # 约束3: special_eff最多1个元素
    if len(special_set) > 1:
        if pred_probs is not None and 'special_eff' in pred_probs:
            # 保留概率最高的
            element_mapping = ["Fire", "Ice", "Poison", "Blunt", "Lightning"]
            special_probs = pred_probs['special_eff']
            
            best_element = None
            best_prob = -1
            for element in special_set:
                idx = element_mapping.index(element)
                if special_probs[idx] > best_prob:
                    best_prob = special_probs[idx]
                    best_element = element
            
            special_set = {best_element} if best_element else set()
        else:
            # 没有概率信息：保留第一个
            special_set = {list(special_set)[0]}
    
    # 更新结果
    result['weak'] = sorted(list(weak_set))
    result['resist'] = sorted(list(resist_set))
    result['special_eff'] = sorted(list(special_set))
    
    return result


def validate_prediction(pred_label: Dict[str, List[str]]) -> Dict[str, bool]:
    """验证预测是否满足所有约束
    
    Returns:
        validation_results: 各约束的验证结果
    """
    weak_set = set(pred_label.get('weak', []))
    resist_set = set(pred_label.get('resist', []))
    special_set = set(pred_label.get('special_eff', []))
    
    results = {
        'weak_resist_disjoint': len(weak_set & resist_set) == 0,
        'special_resist_disjoint': len(special_set & resist_set) == 0,
        'special_at_most_one': len(special_set) <= 1,
        'best_atk_spd_single': len(pred_label.get('best_atk_spd', [])) == 1,
        'slow_eff_single': len(pred_label.get('slow_eff', [])) == 1,
        'occurrence_single': len(pred_label.get('occurrence', [])) == 1,
    }
    
    results['all_valid'] = all(results.values())
    
    return results


def analyze_constraint_violations(predictions: List[Dict[str, List[str]]]) -> Dict:
    """分析一批预测中的约束违反情况
    
    Args:
        predictions: 预测结果列表
        
    Returns:
        statistics: 违反统计信息
    """
    total = len(predictions)
    violations = {
        'weak_resist_overlap': 0,
        'special_resist_overlap': 0,
        'special_multiple': 0,
        'best_atk_spd_not_single': 0,
        'slow_eff_not_single': 0,
        'occurrence_not_single': 0,
    }
    
    for pred in predictions:
        weak_set = set(pred.get('weak', []))
        resist_set = set(pred.get('resist', []))
        special_set = set(pred.get('special_eff', []))
        
        if weak_set & resist_set:
            violations['weak_resist_overlap'] += 1
        if special_set & resist_set:
            violations['special_resist_overlap'] += 1
        if len(special_set) > 1:
            violations['special_multiple'] += 1
        if len(pred.get('best_atk_spd', [])) != 1:
            violations['best_atk_spd_not_single'] += 1
        if len(pred.get('slow_eff', [])) != 1:
            violations['slow_eff_not_single'] += 1
        if len(pred.get('occurrence', [])) != 1:
            violations['occurrence_not_single'] += 1
    
    # 计算百分比
    statistics = {
        'total_predictions': total,
        'violations': violations,
        'violation_rates': {
            k: f"{v/total*100:.2f}%" for k, v in violations.items()
        },
        'clean_predictions': total - max(violations.values()),
        'clean_rate': f"{(total - max(violations.values()))/total*100:.2f}%"
    }
    
    return statistics


if __name__ == '__main__':
    # 测试约束应用
    print("测试约束应用...")
    
    # 测试1: weak和resist重叠
    test_pred_1 = {
        'best_atk_spd': ['Fast'],
        'weak': ['Fire', 'Ice'],
        'resist': ['Ice', 'Poison'],  # Ice与weak重叠
        'special_eff': [],
        'slow_eff': ['Normal'],
        'occurrence': ['Single']
    }
    
    print("\n测试1 - weak和resist重叠:")
    print(f"原始: {test_pred_1}")
    constrained_1 = apply_constraints(test_pred_1)
    print(f"约束后: {constrained_1}")
    print(f"验证: {validate_prediction(constrained_1)}")
    
    # 测试2: special_eff多个值
    test_pred_2 = {
        'best_atk_spd': ['Fast'],
        'weak': ['Fire'],
        'resist': ['Ice'],
        'special_eff': ['Fire', 'Lightning'],  # 多个值
        'slow_eff': ['Normal'],
        'occurrence': ['Single']
    }
    
    print("\n测试2 - special_eff多个值:")
    print(f"原始: {test_pred_2}")
    constrained_2 = apply_constraints(test_pred_2)
    print(f"约束后: {constrained_2}")
    print(f"验证: {validate_prediction(constrained_2)}")
    
    # 测试3: special_eff与resist重叠
    test_pred_3 = {
        'best_atk_spd': ['Fast'],
        'weak': ['Fire'],
        'resist': ['Ice', 'Poison'],
        'special_eff': ['Poison'],  # 与resist重叠
        'slow_eff': ['Normal'],
        'occurrence': ['Single']
    }
    
    print("\n测试3 - special_eff与resist重叠:")
    print(f"原始: {test_pred_3}")
    constrained_3 = apply_constraints(test_pred_3)
    print(f"约束后: {constrained_3}")
    print(f"验证: {validate_prediction(constrained_3)}")
    
    print("\n✓ 所有测试完成")

