"""
基于预训练语言模型的怪物属性预测模型
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from typing import Dict


class MonsterAttributePredictor(nn.Module):
    """怪物属性预测模型
    
    架构：
    1. 预训练语言模型作为编码器
    2. 多个分类头分别预测6个属性
    3. 支持端到端训练
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        num_labels_per_attr: Dict[str, int] = None,
        dropout: float = 0.1
    ):
        """
        Args:
            model_name: 预训练模型名称
            num_labels_per_attr: 每个属性的标签数量
            dropout: dropout率
        """
        super().__init__()
        
        # 加载预训练模型
        self.encoder = AutoModel.from_pretrained(model_name)
        config = AutoConfig.from_pretrained(model_name)
        hidden_size = config.hidden_size
        
        # 属性列表
        self.label_keys = ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]
        
        # 默认标签数量
        if num_labels_per_attr is None:
            num_labels_per_attr = {
                "best_atk_spd": 3,
                "weak": 5,
                "resist": 5,
                "special_eff": 5,
                "slow_eff": 3,
                "occurrence": 5
            }
        
        self.num_labels_per_attr = num_labels_per_attr
        
        # 为每个属性创建分类头
        self.classifiers = nn.ModuleDict()
        for key in self.label_keys:
            num_labels = num_labels_per_attr[key]
            self.classifiers[key] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, num_labels)
            )
        
        self.total_labels = sum(num_labels_per_attr.values())
    
    def forward(self, input_ids, attention_mask, return_dict=False):
        """
        Args:
            input_ids: shape=(batch_size, seq_len)
            attention_mask: shape=(batch_size, seq_len)
            return_dict: 如果为True，返回字典；否则返回合并的tensor（向后兼容）
            
        Returns:
            如果return_dict=True: 返回 Dict[str, Tensor]，每个属性的logits
            如果return_dict=False: 返回 shape=(batch_size, total_labels) 合并所有属性的logits
        """
        # 编码
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # 使用[CLS] token的表示
        pooled_output = outputs.last_hidden_state[:, 0]  # (batch_size, hidden_size)
        
        # 对每个属性进行分类
        logits_dict = {}
        all_logits = []
        for key in self.label_keys:
            logits = self.classifiers[key](pooled_output)  # (batch_size, num_labels)
            logits_dict[key] = logits
            all_logits.append(logits)
        
        if return_dict:
            return logits_dict
        else:
            # 合并所有logits（向后兼容）
            merged_logits = torch.cat(all_logits, dim=1)  # (batch_size, total_labels)
            return merged_logits
    
    def predict(self, input_ids, attention_mask, threshold: float = 0.5):
        """预测并返回概率（正确处理单标签和多标签属性）
        
        Args:
            input_ids: shape=(batch_size, seq_len)
            attention_mask: shape=(batch_size, seq_len)
            threshold: 阈值（未使用，保留以兼容现有代码）
            
        Returns:
            probs: shape=(batch_size, total_labels) 的概率向量
        """
        # 获取分离的logits
        logits_dict = self.forward(input_ids, attention_mask, return_dict=True)
        
        # ⭐ 单标签属性列表（special_eff现在是单标签6分类）
        single_label_keys = ['best_atk_spd', 'slow_eff', 'occurrence', 'special_eff']
        
        # 对每个属性应用正确的激活函数
        all_probs = []
        for key in self.label_keys:
            logits = logits_dict[key]
            
            if key in single_label_keys:
                # ⭐ 单标签（包括special_eff）：使用softmax
                probs = torch.softmax(logits, dim=-1)
            else:
                # 多标签：使用sigmoid
                probs = torch.sigmoid(logits)
            
            all_probs.append(probs)
        
        # 合并所有概率
        merged_probs = torch.cat(all_probs, dim=1)  # (batch_size, total_labels)
        
        return merged_probs


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits, targets):
        """
        Args:
            logits: shape=(batch_size, num_classes)
            targets: shape=(batch_size, num_classes) 多热编码
        """
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        
        focal_weight = (1 - pt) ** self.gamma
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        loss = alpha_weight * focal_weight * bce_loss
        
        return loss.mean()


class HybridLoss(nn.Module):
    """混合损失：单标签用CrossEntropy（带类别权重），多标签用BCE + Focal Loss
    
    解决问题：
    1. 单标签分类（best_atk_spd等）用BCE会导致模型只预测众数
    2. 数据不平衡需要类别权重来平衡不同类别的学习
    """
    
    def __init__(
        self, 
        num_labels_per_attr: Dict[str, int],
        alpha: float = 0.25, 
        gamma: float = 2.0, 
        focal_weight: float = 0.5,
        class_weights: Dict[str, torch.Tensor] = None,
        train_mode: str = 'all',
        multilabel_weight: float = 1.0
    ):
        """
        Args:
            num_labels_per_attr: 每个属性的标签数量
            alpha: Focal Loss参数
            gamma: Focal Loss参数  
            focal_weight: Focal Loss权重
            class_weights: 单标签属性的类别权重（可选）
            train_mode: 训练模式 - 'all'(全部), 'single'(仅单标签), 'multi'(仅多标签)
            multilabel_weight: 多标签任务的权重系数
        """
        super().__init__()
        
        self.label_keys = ["best_atk_spd", "weak", "resist", "special_eff", "slow_eff", "occurrence"]
        self.num_labels_per_attr = num_labels_per_attr
        
        # ⭐ 单标签属性列表（special_eff现在是单标签6分类）
        self.single_label_keys = ['best_atk_spd', 'slow_eff', 'occurrence', 'special_eff']
        # ⭐ 多标签属性列表（只有weak和resist）
        self.multi_label_keys = ['weak', 'resist']
        
        # 训练模式
        assert train_mode in ['all', 'single', 'multi'], \
            f"train_mode must be 'all', 'single', or 'multi', got {train_mode}"
        self.train_mode = train_mode
        self.multilabel_weight = multilabel_weight
        
        # 多标签损失
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.focal_weight = focal_weight
        
        # 单标签损失（CrossEntropy，带类别权重和label smoothing）
        self.ce_losses = nn.ModuleDict()
        for key in self.single_label_keys:
            weight = class_weights.get(key) if class_weights else None
            # ⭐ 添加 label_smoothing=0.1 防止过拟合
            self.ce_losses[key] = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.1)
    
    def forward(self, logits, targets):
        """
        Args:
            logits: shape=(batch_size, total_labels)
            targets: shape=(batch_size, total_labels) 多热编码
            
        Returns:
            total_loss: 加权平均的总损失
        """
        total_loss = 0.0
        offset = 0
        num_computed_tasks = 0
        
        # 根据训练模式决定计算哪些任务的损失
        if self.train_mode == 'single':
            active_keys = self.single_label_keys
        elif self.train_mode == 'multi':
            active_keys = self.multi_label_keys
        else:  # 'all'
            active_keys = self.label_keys
        
        for key in self.label_keys:
            num_labels = self.num_labels_per_attr[key]
            attr_logits = logits[:, offset:offset + num_labels]
            attr_targets = targets[:, offset:offset + num_labels]
            
            # 只计算激活任务的损失
            if key in active_keys:
                if key in self.single_label_keys:
                    # 单标签：使用CrossEntropyLoss
                    # 将多热编码转为类别索引
                    target_indices = torch.argmax(attr_targets, dim=1)
                    loss = self.ce_losses[key](attr_logits, target_indices)
                else:
                    # 多标签：使用BCE + Focal Loss
                    bce_loss = self.bce(attr_logits, attr_targets)
                    focal_loss = self.focal(attr_logits, attr_targets)
                    loss = (1 - self.focal_weight) * bce_loss + self.focal_weight * focal_loss
                    # 应用多标签权重
                    loss = loss * self.multilabel_weight
                
                total_loss += loss
                num_computed_tasks += 1
            
            offset += num_labels
        
        # 返回平均损失（对激活的属性）
        return total_loss / num_computed_tasks if num_computed_tasks > 0 else total_loss


class CombinedLoss(nn.Module):
    """组合损失：BCE + Focal Loss（向后兼容，已被HybridLoss取代）"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, focal_weight: float = 0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.focal_weight = focal_weight
    
    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        focal_loss = self.focal(logits, targets)
        
        return (1 - self.focal_weight) * bce_loss + self.focal_weight * focal_loss

