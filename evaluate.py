"""
评估脚本 - 详细分析模型性能
"""

import torch
import argparse
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import MonsterDataset, evaluate_prediction
from inference import MonsterPredictor


def analyze_by_attribute(results):
    """按属性分析得分"""
    print("\n" + "=" * 70)
    print(" " * 25 + "按属性分析")
    print("=" * 70)
    
    attr_scores = defaultdict(list)
    
    for result in results:
        scores = result['scores']
        for key, score in scores.items():
            if key != 'average':
                attr_scores[key].append(score)
    
    print(f"\n{'属性':<20} {'平均得分':<12} {'最低':<10} {'最高':<10} {'标准差':<10}")
    print("-" * 70)
    
    for key in ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]:
        scores = attr_scores[key]
        avg = np.mean(scores)
        min_score = np.min(scores)
        max_score = np.max(scores)
        std = np.std(scores)
        
        print(f"{key:<20} {avg:>10.2f}   {min_score:>8.2f}   {max_score:>8.2f}   {std:>8.2f}")


def analyze_by_round(results):
    """按轮次分析得分"""
    print("\n" + "=" * 70)
    print(" " * 25 + "按轮次分析")
    print("=" * 70)
    
    round_scores = defaultdict(list)
    
    for result in results:
        round_id = result['round_id']
        score = result['scores']['average']
        round_scores[round_id].append(score)
    
    print(f"\n{'轮次':<10} {'平均得分':<12} {'样本数':<10}")
    print("-" * 40)
    
    for round_id in sorted(round_scores.keys()):
        scores = round_scores[round_id]
        avg = np.mean(scores)
        count = len(scores)
        print(f"{round_id:<10} {avg:>10.2f}   {count:>8}")


def analyze_error_cases(results, top_k=10):
    """分析得分最低的案例"""
    print("\n" + "=" * 70)
    print(" " * 25 + f"最差的{top_k}个预测")
    print("=" * 70)
    
    # 按平均得分排序
    sorted_results = sorted(results, key=lambda x: x['scores']['average'])
    
    for i, result in enumerate(sorted_results[:top_k], 1):
        print(f"\n--- 案例 {i} ---")
        print(f"游戏ID: {result['game_id']}, 轮次: {result['round_id']}")
        print(f"怪物: {result['monster_name']}")
        print(f"总得分: {result['scores']['average']:.2f}")
        
        pred = result['prediction']
        true = result['true_label']
        
        # 显示差异
        for key in ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]:
            pred_val = set(pred[key])
            true_val = set(true[key])
            
            if pred_val != true_val:
                print(f"  {key}:")
                print(f"    预测: {pred_val}")
                print(f"    真实: {true_val}")
                print(f"    得分: {result['scores'][key]:.2f}")


def analyze_perfect_cases(results):
    """分析满分案例"""
    print("\n" + "=" * 70)
    print(" " * 25 + "满分案例统计")
    print("=" * 70)
    
    perfect_count = sum(1 for r in results if r['scores']['average'] == 100.0)
    total_count = len(results)
    
    print(f"\n满分案例: {perfect_count} / {total_count} ({perfect_count/total_count*100:.2f}%)")
    
    # 按属性统计满分
    attr_perfect = defaultdict(int)
    
    for result in results:
        for key in ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]:
            if result['scores'][key] == 100.0:
                attr_perfect[key] += 1
    
    print(f"\n{'属性':<20} {'满分数':<12} {'占比':<10}")
    print("-" * 50)
    
    for key in ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]:
        count = attr_perfect[key]
        ratio = count / total_count * 100
        print(f"{key:<20} {count:>10}   {ratio:>8.2f}%")


def main(args):
    """运行评估"""
    print("\n" + "=" * 70)
    print(" " * 20 + "怪物属性预测 - 模型评估")
    print("=" * 70)
    
    # 多标签属性的特定阈值
    thresholds = {
        'weak': args.threshold_weak,
        'resist': args.threshold_resist,
        'special_eff': args.threshold_special
    }
    
    print(f"\n使用的阈值配置:")
    print(f"  weak: {args.threshold_weak}")
    print(f"  resist: {args.threshold_resist}")
    print(f"  special_eff: {args.threshold_special}")
    
    # 创建预测器
    predictor = MonsterPredictor(
        checkpoint_path=args.checkpoint,
        model_name=args.model_name,
        threshold=args.threshold,
        thresholds=thresholds,
        max_length=args.max_length
    )
    
    # 加载测试数据
    print(f"\n加载测试数据: {args.test_data}")
    with open(args.test_data, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # 按游戏组织数据
    from collections import defaultdict
    game_data = defaultdict(list)
    for item in test_data:
        game_data[item['game_id']].append(item)
    
    print(f"测试集: {len(test_data)} 个样本, {len(game_data)} 局游戏")
    
    # 进行推理
    print("\n开始推理...")
    results = []
    
    for game_id, rounds in tqdm(game_data.items(), desc="推理进度"):
        # 按round_id排序
        rounds = sorted(rounds, key=lambda x: x['round_id'])
        
        # 累积描述
        descriptions_history = []
        
        for round_data in rounds:
            description = round_data['description']
            monster_name = round_data['monster_name']
            true_label = round_data['label']
            
            # 预测
            pred_label = predictor.predict(
                description,
                monster_name,
                descriptions_history.copy()
            )
            
            # 计算得分
            scores = evaluate_prediction(pred_label, true_label)
            
            # 记录结果
            result = {
                'game_id': game_id,
                'round_id': round_data['round_id'],
                'monster_name': monster_name,
                'prediction': pred_label,
                'true_label': true_label,
                'scores': scores
            }
            results.append(result)
            
            # 更新历史
            descriptions_history.append(description)
    
    # 计算总体得分
    overall_avg = np.mean([r['scores']['average'] for r in results])
    
    print("\n" + "=" * 70)
    print(f" " * 25 + f"总体平均得分: {overall_avg:.2f}")
    print("=" * 70)
    
    # 详细分析
    analyze_by_attribute(results)
    analyze_by_round(results)
    analyze_perfect_cases(results)
    analyze_error_cases(results, top_k=args.show_errors)
    
    # 保存结果
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'overall_score': overall_avg,
                'results': results
            }, f, indent=2, ensure_ascii=False)
        
        print(f"\n详细结果已保存到: {output_path}")
    
    print("\n" + "=" * 70)
    print(" " * 25 + "评估完成！")
    print("=" * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Monster Attribute Predictor')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--test_data', type=str, required=True,
                        help='Path to test data (rnd.json)')
    parser.add_argument('--model_name', type=str, default='microsoft/deberta-v3-base',
                        help='Pretrained model name')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Default prediction threshold')
    parser.add_argument('--threshold_weak', type=float, default=0.4,
                        help='Threshold for weak attribute')
    parser.add_argument('--threshold_resist', type=float, default=0.4,
                        help='Threshold for resist attribute')
    parser.add_argument('--threshold_special', type=float, default=0.6,
                        help='Threshold for special_eff attribute')
    parser.add_argument('--max_length', type=int, default=2048,
                        help='Maximum sequence length')
    parser.add_argument('--output', type=str, default='./evaluation_results.json',
                        help='Output path for results')
    parser.add_argument('--show_errors', type=int, default=10,
                        help='Number of error cases to show')
    
    args = parser.parse_args()
    main(args)

