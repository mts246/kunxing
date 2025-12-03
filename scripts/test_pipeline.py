"""
快速测试脚本 - 验证数据加载和模型前向传播
"""

import torch
from transformers import AutoTokenizer
from dataset import MonsterDataset, evaluate_prediction
from model import MonsterAttributePredictor
import json


def test_dataset():
    """测试数据集加载"""
    print("=" * 50)
    print("测试数据集加载...")
    print("=" * 50)
    
    # 使用较小的长度进行快速测试
    tokenizer = AutoTokenizer.from_pretrained('allenai/longformer-base-4096')
    
    # 加载训练数据
    train_dataset = MonsterDataset(
        data_path='/home/cervol/infer/data/train/rnd.json',
        tokenizer=tokenizer,
        max_length=1024  # 测试用中等长度（完整训练用4096）
    )
    
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"总标签数: {train_dataset.total_labels}")
    print(f"各属性标签数: {train_dataset.num_labels_per_attr}")
    
    # 查看第一个样本
    sample = train_dataset[0]
    print(f"\n第一个样本:")
    print(f"  input_ids shape: {sample['input_ids'].shape}")
    print(f"  attention_mask shape: {sample['attention_mask'].shape}")
    print(f"  labels shape: {sample['labels'].shape}")
    print(f"  game_id: {sample['game_id']}")
    print(f"  round_id: {sample['round_id']}")
    print(f"  monster_name: {sample['monster_name']}")
    
    # 测试编码解码
    print(f"\n测试标签编码解码:")
    original_label = train_dataset.samples[0]['label']
    print(f"  原始标签: {original_label}")
    
    encoded = train_dataset.encode_label(original_label)
    print(f"  编码后: {encoded}")
    print(f"  非零元素数: {encoded.sum().item()}")
    
    decoded = train_dataset.decode_prediction(encoded, threshold=0.5)
    print(f"  解码后: {decoded}")
    
    # 测试评分
    scores = evaluate_prediction(decoded, original_label)
    print(f"\n评分测试:")
    for key, score in scores.items():
        print(f"  {key}: {score:.2f}")
    
    print("\n✓ 数据集测试通过!")
    return train_dataset


def test_model(dataset):
    """测试模型前向传播"""
    print("\n" + "=" * 50)
    print("测试模型...")
    print("=" * 50)
    
    # 创建模型
    model = MonsterAttributePredictor(
        model_name='allenai/longformer-base-4096',
        num_labels_per_attr=dataset.num_labels_per_attr,
        dropout=0.1
    )
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # 测试前向传播
    batch_size = 2
    sample_batch = {
        'input_ids': torch.stack([dataset[i]['input_ids'] for i in range(batch_size)]),
        'attention_mask': torch.stack([dataset[i]['attention_mask'] for i in range(batch_size)]),
        'labels': torch.stack([dataset[i]['labels'] for i in range(batch_size)])
    }
    
    print(f"\n批次形状:")
    print(f"  input_ids: {sample_batch['input_ids'].shape}")
    print(f"  attention_mask: {sample_batch['attention_mask'].shape}")
    print(f"  labels: {sample_batch['labels'].shape}")
    
    # 前向传播
    model.eval()
    with torch.no_grad():
        logits = model(sample_batch['input_ids'], sample_batch['attention_mask'])
        probs = torch.sigmoid(logits)
    
    print(f"\n输出形状:")
    print(f"  logits: {logits.shape}")
    print(f"  probs: {probs.shape}")
    print(f"  probs范围: [{probs.min():.3f}, {probs.max():.3f}]")
    
    # 测试预测
    for i in range(batch_size):
        pred_label = dataset.decode_prediction(probs[i])
        true_label = dataset.samples[i]['label']
        
        print(f"\n样本 {i}:")
        print(f"  预测: {pred_label}")
        print(f"  真实: {true_label}")
        
        scores = evaluate_prediction(pred_label, true_label)
        print(f"  得分: {scores['average']:.2f}")
    
    print("\n✓ 模型测试通过!")
    return model


def test_loss(model, dataset):
    """测试损失函数"""
    print("\n" + "=" * 50)
    print("测试损失函数...")
    print("=" * 50)
    
    from model import CombinedLoss
    
    criterion = CombinedLoss(alpha=0.25, gamma=2.0, focal_weight=0.5)
    
    # 创建一个小批次
    batch_size = 4
    sample_batch = {
        'input_ids': torch.stack([dataset[i]['input_ids'] for i in range(batch_size)]),
        'attention_mask': torch.stack([dataset[i]['attention_mask'] for i in range(batch_size)]),
        'labels': torch.stack([dataset[i]['labels'] for i in range(batch_size)])
    }
    
    # 计算损失
    logits = model(sample_batch['input_ids'], sample_batch['attention_mask'])
    loss = criterion(logits, sample_batch['labels'])
    
    print(f"损失值: {loss.item():.4f}")
    
    # 测试反向传播
    loss.backward()
    
    # 检查梯度
    has_grad = sum(1 for p in model.parameters() if p.grad is not None)
    total_params = sum(1 for _ in model.parameters())
    
    print(f"有梯度的参数: {has_grad}/{total_params}")
    
    print("\n✓ 损失函数测试通过!")


def test_data_accumulation():
    """测试多轮文本累积逻辑"""
    print("\n" + "=" * 50)
    print("测试文本累积逻辑...")
    print("=" * 50)
    
    tokenizer = AutoTokenizer.from_pretrained('allenai/longformer-base-4096')
    dataset = MonsterDataset(
        data_path='/home/cervol/infer/data/train/rnd.json',
        tokenizer=tokenizer,
        max_length=1024
    )
    
    # 检查同一局游戏的不同轮次
    game_0_rounds = [s for s in dataset.samples if s['game_id'] == 0]
    
    print(f"游戏0的轮次数: {len(game_0_rounds)}")
    
    for round_data in game_0_rounds:
        text_length = len(round_data['text'])
        print(f"\n轮次 {round_data['round_id']}:")
        print(f"  文本长度: {text_length} 字符")
        print(f"  怪物名称: {round_data['monster_name']}")
    
    # 验证文本确实在累积
    if len(game_0_rounds) >= 2:
        round_0_text = game_0_rounds[0]['text']
        round_1_text = game_0_rounds[1]['text']
        
        # 第二轮应该包含第一轮的文本
        assert round_0_text in round_1_text, "文本累积逻辑错误!"
        print("\n✓ 文本累积逻辑正确!")
    else:
        print("\n⚠ 警告: 游戏0只有一轮，无法测试累积")


def main():
    """运行所有测试"""
    print("\n" + "=" * 70)
    print(" " * 20 + "开始测试推理任务流程")
    print("=" * 70)
    
    try:
        # 测试数据集
        dataset = test_dataset()
        
        # 测试文本累积
        test_data_accumulation()
        
        # 测试模型
        model = test_model(dataset)
        
        # 测试损失
        test_loss(model, dataset)
        
        print("\n" + "=" * 70)
        print(" " * 25 + "✓ 所有测试通过!")
        print("=" * 70)
        print("\n现在可以开始训练了！运行:")
        print("  python train.py --batch_size 4 --epochs 10")
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())

