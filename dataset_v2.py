"""
改进的数据集：智能提取相关句子，大幅提升信噪比
基于 baseline_old/preprocess_v2.py 的简化版本
"""

import json
import re
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Any
from collections import defaultdict
from constraints import apply_constraints


def extract_relevant_sentences(text: str, monster_name: str) -> List[str]:
    """提取与目标怪物相关的句子
    
    相关性判断：
    1. 包含怪物名称
    2. 包含属性关键词（weak, resist, effective等）
    """
    # 分割句子
    sentences = [s.strip() for s in re.split(r'[.!?]\s+', text) if len(s.strip()) > 20]
    
    relevant = []
    monster_lower = monster_name.lower()
    
    # 属性关键词
    attribute_keywords = [
        # 弱点和抗性
        'weak', 'weakness', 'vulnerable', 'effective', 'suffers', 
        'falters', 'seeps', 'shatters', 'rends', 'strikes down',
        'resist', 'shrug', 'glances off', 'barely', 'little effect',
        
        # 元素
        'fire', 'ice', 'poison', 'blunt', 'lightning',
        'flame', 'frost', 'venom', 'toxic', 'storm', 'thunder',
        
        # 速度和出现模式
        'fast', 'slow', 'rapid', 'quick', 'haste', 'successive',
        'single', 'double', 'triple', 'pairs', 'trio', 'group',
        'dense', 'sparse', 'scattered', 'clustered', 'crowded',
        
        # 特殊效果
        'shield', 'damage', 'attack', 'speed', 'defense',
    ]
    
    for sent in sentences:
        sent_lower = sent.lower()
        
        # 优先级1: 包含怪物名
        if monster_lower in sent_lower:
            relevant.append(sent)
            continue
        
        # 优先级2: 包含多个属性关键词
        keyword_count = sum(1 for kw in attribute_keywords if kw in sent_lower)
        if keyword_count >= 2:  # 至少包含2个关键词
            relevant.append(sent)
    
    return relevant


class MonsterDatasetV2(Dataset):
    """改进的怪物属性预测数据集
    
    改进点：
    1. 智能提取相关句子，过滤无关文本
    2. 大幅提升信噪比（从13%提升到70%+）
    3. 减少序列长度（从1548 tokens减少到400 tokens）
    """
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 1024):
        """
        Args:
            data_path: rnd.json文件路径
            tokenizer: 用于文本编码的tokenizer
            max_length: 最大token长度（建议1024）
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 属性定义
        self.label_keys = ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]
        
        # 构建标签映射
        self.label_mappings = {
            "best_atk_spd": ["Fast", "Normal", "Slow"],
            "weak": ["Fire", "Ice", "Poison", "Blunt", "Lightning"],
            "resist": ["Fire", "Ice", "Poison", "Blunt", "Lightning"],
            "special_eff": ["Fire", "Ice", "Poison", "Blunt", "Lightning", "None"],  # ⭐ 6分类：添加"None"
            "slow_eff": ["Resist", "Normal", "Weak"],
            "occurrence": ["Single", "Double", "Triple", "Sparse", "Dense"]
        }
        
        # 计算每个属性的标签数量
        self.num_labels_per_attr = {key: len(values) for key, values in self.label_mappings.items()}
        self.total_labels = sum(self.num_labels_per_attr.values())
        
        # ⭐ 标记单标签和多标签属性（special_eff现在是单标签）
        self.single_label_keys = ['best_atk_spd', 'slow_eff', 'occurrence', 'special_eff']
        self.multi_label_keys = ['weak', 'resist']
        
        # 组织数据：使用智能提取
        self.samples = self._prepare_samples()
        
    def _prepare_samples(self) -> List[Dict[str, Any]]:
        """准备样本，使用智能句子提取"""
        samples = []
        game_descriptions = defaultdict(list)
        
        for item in self.data:
            game_id = item['game_id']
            round_id = item['round_id']
            description = item['description']
            monster_name = item['monster_name']
            label = item['label']
            
            # 智能提取当前轮的相关句子
            current_relevant = extract_relevant_sentences(description, monster_name)
            
            # 智能提取历史轮的相关句子（最多保留最近2轮）
            history_relevant = []
            recent_history = game_descriptions[game_id][-2:]  # 最近2轮历史
            
            for hist_text in recent_history:
                hist_sents = extract_relevant_sentences(hist_text, monster_name)
                history_relevant.extend(hist_sents)
            
            # 组合文本：当前 + 历史
            # 限制历史句子数量，避免过长
            history_relevant = history_relevant[-10:]  # 最多10个历史句子
            
            all_relevant = current_relevant + history_relevant
            accumulated_text = " ".join(all_relevant)
            
            # 如果提取失败（极少情况），使用原始文本的前1000字符
            if not accumulated_text.strip():
                accumulated_text = description[:1000]
                print(f"Warning: No relevant sentences extracted for {monster_name}, using truncated text")
            
            samples.append({
                'text': accumulated_text,
                'monster_name': monster_name,
                'label': label,
                'game_id': game_id,
                'round_id': round_id
            })
            
            # 添加当前描述到历史中
            game_descriptions[game_id].append(description)
        
        return samples
    
    def encode_label(self, label: Dict[str, List[str]]) -> torch.Tensor:
        """将标签编码为向量
        
        对于单标签属性（包括 special_eff）：使用 one-hot 编码
        对于多标签属性（weak, resist）：使用 multi-hot 编码
        """
        multi_hot = torch.zeros(self.total_labels, dtype=torch.float32)
        
        offset = 0
        for key in self.label_keys:
            values = label.get(key, [])
            mapping = self.label_mappings[key]
            num_classes = len(mapping)
            
            if key in self.single_label_keys:
                # ⭐ 单标签编码（包括 special_eff）
                if key == 'special_eff':
                    if len(values) == 0:
                        # 空 → "None" 类（索引5）
                        idx = mapping.index("None")
                    elif len(values) == 1:
                        # 一个元素 → 对应的索引
                        idx = mapping.index(values[0])
                    else:
                        # 多个元素（不应该发生，取第一个）
                        print(f"Warning: special_eff has multiple values: {values}, using first")
                        idx = mapping.index(values[0])
                    
                    # One-hot 编码
                    multi_hot[offset + idx] = 1.0
                else:
                    # 其他单标签（best_atk_spd, slow_eff, occurrence）
                    if len(values) > 0:
                        idx = mapping.index(values[0])
                        multi_hot[offset + idx] = 1.0
            else:
                # ⭐ 多标签编码（weak, resist）
                for value in values:
                    if value in mapping:
                        idx = mapping.index(value)
                        multi_hot[offset + idx] = 1.0
            
            offset += num_classes
        
        return multi_hot
    
    def decode_prediction(self, pred_tensor: torch.Tensor, threshold: float = 0.5, 
                         thresholds: Dict[str, float] = None, apply_constraint: bool = True,
                         use_dynamic: bool = True, margin: float = 0.15) -> Dict[str, List[str]]:
        """将预测向量解码为标签字典"""
        if thresholds is None:
            thresholds = {}
        
        pred_label = {}
        pred_probs = {}
        offset = 0
        
        for key in self.label_keys:
            mapping = self.label_mappings[key]
            num_classes = len(mapping)
            
            attr_pred = pred_tensor[offset:offset + num_classes]
            pred_probs[key] = attr_pred
            
            # ⭐ 单标签属性：直接选最高的（包括 special_eff）
            if key in self.single_label_keys:
                best_idx = torch.argmax(attr_pred).item()
                
                if key == 'special_eff':
                    # ⭐ special_eff: 如果选中"None"，返回空列表
                    if mapping[best_idx] == "None":
                        selected = []
                    else:
                        selected = [mapping[best_idx]]
                else:
                    # 其他单标签
                    selected = [mapping[best_idx]]
            else:
                # ⭐ 多标签属性（weak, resist）：使用动态阈值或固定阈值
                if use_dynamic:
                    max_prob = attr_pred.max().item()
                    dynamic_threshold = max_prob - margin
                    
                    selected = []
                    for i, prob in enumerate(attr_pred):
                        if prob >= dynamic_threshold:
                            selected.append(mapping[i])
                    
                    # weak/resist 必须至少有一个（保底机制）
                    if len(selected) == 0:
                        best_idx = torch.argmax(attr_pred).item()
                        selected = [mapping[best_idx]]
                    
                    # 如果只选中一个，检查第二个是否也接近
                    if len(selected) == 1:
                        sorted_probs, sorted_indices = torch.sort(attr_pred, descending=True)
                        second_prob = sorted_probs[1].item()
                        if second_prob >= max_prob - 0.05:
                            selected.append(mapping[sorted_indices[1].item()])
                else:
                    # weak/resist 使用固定阈值
                    attr_threshold = thresholds.get(key, threshold)
                    
                    selected = []
                    for i, prob in enumerate(attr_pred):
                        if prob >= attr_threshold:
                            selected.append(mapping[i])
                    
                    # weak/resist 必须至少有一个（保底机制）
                    if len(selected) == 0:
                        best_idx = torch.argmax(attr_pred).item()
                        selected = [mapping[best_idx]]
            
            pred_label[key] = selected
            offset += num_classes
        
        if apply_constraint:
            pred_label = apply_constraints(pred_label, pred_probs)
        
        return pred_label
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 构建增强的结构化 prompt（更明确的单标签指导）
        prompt = f"""Task: Classify monster attributes based on description.

Monster Name: {sample['monster_name']}

Description:
{sample['text']}

Required Classifications:
1. Best Attack Speed (select ONE): Fast | Normal | Slow
2. Slow Effect Resistance (select ONE): Resist | Normal | Weak  
3. Occurrence Pattern (select ONE): Single | Double | Triple | Sparse | Dense
4. Special Effect (select ZERO or ONE): None | Fire | Ice | Poison | Blunt | Lightning
5. Weaknesses (can be MULTIPLE): Fire, Ice, Poison, Blunt, Lightning
6. Resistances (can be MULTIPLE): Fire, Ice, Poison, Blunt, Lightning

Note: Weaknesses and Resistances cannot overlap. Special Effect cannot overlap with Resistances.

Output:"""
        
        # Tokenize
        encoding = self.tokenizer(
            prompt,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 编码标签
        label_tensor = self.encode_label(sample['label'])
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': label_tensor,
            'game_id': sample['game_id'],
            'round_id': sample['round_id'],
            'monster_name': sample['monster_name']
        }


def compute_score(pred: List[str], label: List[str]) -> float:
    """计算单个属性的得分（按照比赛规则）"""
    pred_set = set(pred)
    label_set = set(label)
    
    intersection = len(pred_set & label_set)
    union = len(pred_set | label_set)
    
    score = (intersection / union if union > 0 else 1.0) * 100
    return score


def evaluate_prediction(pred_label: Dict[str, List[str]], true_label: Dict[str, List[str]]) -> Dict[str, float]:
    """评估预测结果"""
    label_keys = ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]
    
    scores = {}
    for key in label_keys:
        pred = pred_label.get(key, [])
        true = true_label.get(key, [])
        scores[key] = compute_score(pred, true)
    
    scores['average'] = sum(scores[k] for k in label_keys) / len(label_keys)
    
    return scores

