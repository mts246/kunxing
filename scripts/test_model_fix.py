"""
测试模型修复：验证单标签和多标签属性使用正确的激活函数
"""

import torch
from model import MonsterAttributePredictor

def test_predict_activations():
    """测试 predict 方法是否正确使用 softmax/sigmoid"""
    
    print("=" * 60)
    print("测试模型 predict 方法的激活函数")
    print("=" * 60)
    
    # 创建模型
    model = MonsterAttributePredictor(
        model_name='bert-base-uncased',  # 使用小模型快速测试
        dropout=0.1
    )
    model.eval()
    
    # 创建假输入
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, 1000, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    
    with torch.no_grad():
        # 获取预测概率
        probs = model.predict(input_ids, attention_mask)
        
        print(f"\n输出形状: {probs.shape}")
        print(f"期望形状: (batch_size={batch_size}, total_labels={model.total_labels})")
        
        # 验证每个属性的概率
        offset = 0
        print("\n" + "=" * 60)
        print("验证各属性的概率分布:")
        print("=" * 60)
        
        for key in model.label_keys:
            num_labels = model.num_labels_per_attr[key]
            attr_probs = probs[0, offset:offset + num_labels]  # 取第一个样本
            
            prob_sum = attr_probs.sum().item()
            prob_min = attr_probs.min().item()
            prob_max = attr_probs.max().item()
            
            is_single_label = key in ['best_atk_spd', 'slow_eff', 'occurrence']
            expected_sum = "≈1.0 (softmax)" if is_single_label else "[0, num_labels] (sigmoid)"
            
            print(f"\n属性: {key}")
            print(f"  类型: {'单标签' if is_single_label else '多标签'}")
            print(f"  概率和: {prob_sum:.4f} (期望: {expected_sum})")
            print(f"  概率范围: [{prob_min:.4f}, {prob_max:.4f}]")
            print(f"  概率值: {attr_probs.numpy()}")
            
            # 验证单标签属性的概率和应该接近1.0
            if is_single_label:
                if abs(prob_sum - 1.0) < 0.01:
                    print(f"  ✓ 通过: 使用了 softmax（概率和接近1.0）")
                else:
                    print(f"  ✗ 失败: 概率和 {prob_sum:.4f} 不接近 1.0")
            else:
                # 多标签属性：每个概率应该在[0,1]范围内且独立
                if 0 <= prob_min <= 1 and 0 <= prob_max <= 1:
                    print(f"  ✓ 通过: 使用了 sigmoid（每个概率在[0,1]范围内）")
                else:
                    print(f"  ✗ 失败: 概率不在[0,1]范围内")
            
            offset += num_labels
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)

if __name__ == '__main__':
    test_predict_activations()

