"""
推理脚本 - 用于实际比赛中的预测
"""

import torch
import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer
from typing import Dict, List
import logging

from model import MonsterAttributePredictor
from dataset import MonsterDataset
from constraints import apply_constraints

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MonsterPredictor:
    """怪物属性预测器 - 用于实际推理"""
    
    def __init__(
        self,
        checkpoint_path: str,
        model_name: str = 'allenai/longformer-base-4096',
        device: str = None,
        threshold: float = 0.5,
        thresholds: Dict[str, float] = None,
        use_dynamic: bool = True,
        margin: float = 0.15,
        max_length: int = 4096
    ):
        """
        Args:
            checkpoint_path: 模型检查点路径
            model_name: 预训练模型名称
            device: 设备
            threshold: 默认预测阈值（仅在use_dynamic=False时使用）
            thresholds: 属性特定阈值 {'weak': 0.4, 'resist': 0.4, 'special_eff': 0.6}（仅在use_dynamic=False时使用）
            use_dynamic: 是否使用动态概率差方法（推荐）
            margin: 动态方法的概率差阈值（默认0.15）
            max_length: 最大序列长度
        """
        self.threshold = threshold
        self.thresholds = thresholds or {}
        self.use_dynamic = use_dynamic
        self.margin = margin
        self.max_length = max_length
        
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # 加载tokenizer
        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 标签映射（与dataset.py保持一致）
        self.label_keys = ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]
        self.label_mappings = {
            "best_atk_spd": ["Fast", "Normal", "Slow"],
            "weak": ["Fire", "Ice", "Poison", "Blunt", "Lightning"],
            "resist": ["Fire", "Ice", "Poison", "Blunt", "Lightning"],
            "special_eff": ["Fire", "Ice", "Poison", "Blunt", "Lightning"],
            "slow_eff": ["Resist", "Normal", "Weak"],
            "occurrence": ["Single", "Double", "Triple", "Sparse", "Dense"]
        }
        self.num_labels_per_attr = {key: len(values) for key, values in self.label_mappings.items()}
        
        # 加载模型
        logger.info(f"Loading model from: {checkpoint_path}")
        self.model = MonsterAttributePredictor(
            model_name=model_name,
            num_labels_per_attr=self.num_labels_per_attr
        )
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("Model loaded successfully!")
        if 'best_score' in checkpoint:
            logger.info(f"Model best validation score: {checkpoint['best_score']:.2f}")
    
    def predict(
        self,
        description: str,
        monster_name: str,
        previous_descriptions: List[str] = None
    ) -> Dict[str, List[str]]:
        """预测怪物属性
        
        Args:
            description: 当前轮的描述文本
            monster_name: 怪物名称
            previous_descriptions: 之前轮次的描述（按顺序）
            
        Returns:
            pred_label: 预测的标签字典
        """
        # 累积文本
        if previous_descriptions:
            accumulated_text = "\n\n".join(previous_descriptions + [description])
        else:
            accumulated_text = description
        
        # 构建输入
        prompt = f"Monster Name: {monster_name}\n\nDescription:\n{accumulated_text}\n\nPredict the monster's attributes:"
        
        # Tokenize
        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # 预测
        with torch.no_grad():
            probs = self.model.predict(input_ids, attention_mask)
            probs = probs.squeeze(0).cpu()  # (total_labels,)
        
        # 解码
        pred_label = self._decode_prediction(probs)
        
        return pred_label
    
    def _decode_prediction(self, pred_tensor: torch.Tensor) -> Dict[str, List[str]]:
        """解码预测结果"""
        pred_label = {}
        pred_probs = {}
        offset = 0
        
        for key in self.label_keys:
            mapping = self.label_mappings[key]
            num_classes = len(mapping)
            
            # 提取当前属性的预测
            attr_pred = pred_tensor[offset:offset + num_classes]
            pred_probs[key] = attr_pred
            
            # 单标签属性：直接选最高的
            if key in ['best_atk_spd', 'slow_eff', 'occurrence']:
                best_idx = torch.argmax(attr_pred).item()
                selected = [mapping[best_idx]]
            else:
                # 多标签属性：使用动态方法或固定阈值
                if self.use_dynamic:
                    # 动态方法：选择所有概率 >= (最大概率 - margin) 的元素
                    max_prob = attr_pred.max().item()
                    dynamic_threshold = max_prob - self.margin
                    
                    selected = []
                    for i, prob in enumerate(attr_pred):
                        if prob >= dynamic_threshold:
                            selected.append(mapping[i])
                    
                    # 保底：至少选1个
                    if len(selected) == 0:
                        best_idx = torch.argmax(attr_pred).item()
                        selected = [mapping[best_idx]]
                    
                    # weak和resist如果只选了1个，但第二高的概率也很接近，考虑也选上
                    if len(selected) == 1 and key in ['weak', 'resist']:
                        sorted_probs, sorted_indices = torch.sort(attr_pred, descending=True)
                        second_prob = sorted_probs[1].item()
                        if second_prob >= max_prob - 0.05:
                            selected.append(mapping[sorted_indices[1].item()])
                else:
                    # 固定阈值方法
                    attr_threshold = self.thresholds.get(key, self.threshold)
                    
                    selected = []
                    for i, prob in enumerate(attr_pred):
                        if prob >= attr_threshold:
                            selected.append(mapping[i])
                    
                    # weak和resist如果没选中，至少选概率最高的（保底机制）
                    if len(selected) == 0 and key in ['weak', 'resist']:
                        best_idx = torch.argmax(attr_pred).item()
                        selected = [mapping[best_idx]]
            
            pred_label[key] = selected
            offset += num_classes
        
        # 应用约束
        pred_label = apply_constraints(pred_label, pred_probs)
        
        return pred_label
    
    def batch_predict(
        self,
        descriptions: List[str],
        monster_names: List[str],
        game_contexts: List[List[str]] = None
    ) -> List[Dict[str, List[str]]]:
        """批量预测
        
        Args:
            descriptions: 当前轮描述列表
            monster_names: 怪物名称列表
            game_contexts: 每个样本的历史上下文
            
        Returns:
            predictions: 预测结果列表
        """
        predictions = []
        
        for i, (desc, name) in enumerate(zip(descriptions, monster_names)):
            prev_descs = game_contexts[i] if game_contexts else None
            pred = self.predict(desc, name, prev_descs)
            predictions.append(pred)
        
        return predictions


def main(args):
    """测试推理功能"""
    
    # 创建预测器
    predictor = MonsterPredictor(
        checkpoint_path=args.checkpoint,
        model_name=args.model_name,
        threshold=args.threshold,
        max_length=args.max_length
    )
    
    # 加载测试数据
    logger.info(f"Loading test data from: {args.test_data}")
    with open(args.test_data, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # 按游戏组织数据
    from collections import defaultdict
    game_data = defaultdict(list)
    for item in test_data:
        game_data[item['game_id']].append(item)
    
    # 进行推理
    results = []
    all_scores = []
    
    for game_id, rounds in game_data.items():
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
            from dataset import evaluate_prediction
            scores = evaluate_prediction(pred_label, true_label)
            all_scores.append(scores)
            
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
    
    # 计算平均得分
    avg_scores = {}
    for key in all_scores[0].keys():
        avg_scores[key] = sum(s[key] for s in all_scores) / len(all_scores)
    
    logger.info("\nOverall Scores:")
    for key, score in avg_scores.items():
        logger.info(f"  {key}: {score:.2f}")
    
    # 保存结果
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump({
                'results': results,
                'average_scores': avg_scores
            }, f, indent=2, ensure_ascii=False)
        
        logger.info(f"\nResults saved to: {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Monster Attribute Inference')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--test_data', type=str, required=True,
                        help='Path to test data (rnd.json)')
    parser.add_argument('--model_name', type=str, default='microsoft/deberta-v3-base',
                        help='Pretrained model name')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Prediction threshold')
    parser.add_argument('--max_length', type=int, default=2048,
                        help='Maximum sequence length')
    parser.add_argument('--output', type=str, default='./predictions.json',
                        help='Output path for predictions')
    
    args = parser.parse_args()
    main(args)

