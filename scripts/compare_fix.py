"""
对比修复前后的差异
展示为什么原始代码是错误的
"""

import torch
import torch.nn.functional as F

def compare_activations():
    """对比 sigmoid 和 softmax 的差异"""
    
    print("=" * 70)
    print("激活函数对比：为什么单标签属性需要 softmax 而不是 sigmoid")
    print("=" * 70)
    
    # 模拟一个单标签属性的 logits（例如 best_atk_spd: Fast, Normal, Slow）
    logits = torch.tensor([[2.0, 1.0, 0.5]])  # 模拟模型输出的 logits
    
    print("\n假设模型对 best_atk_spd 输出的 logits: [2.0, 1.0, 0.5]")
    print("  对应类别: [Fast, Normal, Slow]")
    print()
    
    # 错误方法：使用 sigmoid
    print("❌ 错误方法：使用 sigmoid")
    sigmoid_probs = torch.sigmoid(logits)
    print(f"   概率: {sigmoid_probs[0].tolist()}")
    print(f"   概率和: {sigmoid_probs[0].sum().item():.4f}")
    print("   问题：概率和 ≠ 1.0，不是有效的概率分布！")
    print("   - Fast:   {:.2%}".format(sigmoid_probs[0, 0].item()))
    print("   - Normal: {:.2%}".format(sigmoid_probs[0, 1].item()))
    print("   - Slow:   {:.2%}".format(sigmoid_probs[0, 2].item()))
    print()
    
    # 正确方法：使用 softmax
    print("✓ 正确方法：使用 softmax")
    softmax_probs = torch.softmax(logits, dim=-1)
    print(f"   概率: {softmax_probs[0].tolist()}")
    print(f"   概率和: {softmax_probs[0].sum().item():.4f}")
    print("   正确：概率和 = 1.0，是有效的概率分布！")
    print("   - Fast:   {:.2%}".format(softmax_probs[0, 0].item()))
    print("   - Normal: {:.2%}".format(softmax_probs[0, 1].item()))
    print("   - Slow:   {:.2%}".format(softmax_probs[0, 2].item()))
    print()
    
    # 解释为什么这很重要
    print("=" * 70)
    print("为什么这个差异很重要？")
    print("=" * 70)
    print()
    print("1. 训练时使用 CrossEntropyLoss（内部使用 softmax）")
    print("   - 模型学习的是 softmax 概率分布")
    print()
    print("2. 预测时如果使用 sigmoid")
    print("   - 概率分布不一致，导致性能下降")
    print("   - argmax 可能选到错误的类别")
    print()
    print("3. 示例：")
    print(f"   - 使用 sigmoid: argmax = {sigmoid_probs[0].argmax().item()} (类别: {['Fast', 'Normal', 'Slow'][sigmoid_probs[0].argmax().item()]})")
    print(f"   - 使用 softmax: argmax = {softmax_probs[0].argmax().item()} (类别: {['Fast', 'Normal', 'Slow'][softmax_probs[0].argmax().item()]})")
    print()
    
    # 多标签示例
    print("=" * 70)
    print("对比：多标签属性（weak）应该使用 sigmoid")
    print("=" * 70)
    print()
    
    # 模拟多标签 logits（怪物可以同时弱火和弱冰）
    multi_logits = torch.tensor([[2.5, 2.0, -1.0, -0.5, 0.5]])  # Fire, Ice, Poison, Blunt, Lightning
    print("假设模型对 weak 输出的 logits: [2.5, 2.0, -1.0, -0.5, 0.5]")
    print("  对应类别: [Fire, Ice, Poison, Blunt, Lightning]")
    print()
    
    # 正确方法：使用 sigmoid
    print("✓ 正确方法（多标签）：使用 sigmoid")
    multi_sigmoid = torch.sigmoid(multi_logits)
    print(f"   概率: {multi_sigmoid[0].tolist()}")
    print(f"   概率和: {multi_sigmoid[0].sum().item():.4f}")
    print("   - Fire:      {:.2%} → {}".format(multi_sigmoid[0, 0].item(), 
                                                "选中" if multi_sigmoid[0, 0] > 0.5 else "不选"))
    print("   - Ice:       {:.2%} → {}".format(multi_sigmoid[0, 1].item(),
                                                "选中" if multi_sigmoid[0, 1] > 0.5 else "不选"))
    print("   - Poison:    {:.2%} → {}".format(multi_sigmoid[0, 2].item(),
                                                "选中" if multi_sigmoid[0, 2] > 0.5 else "不选"))
    print("   - Blunt:     {:.2%} → {}".format(multi_sigmoid[0, 3].item(),
                                                "选中" if multi_sigmoid[0, 3] > 0.5 else "不选"))
    print("   - Lightning: {:.2%} → {}".format(multi_sigmoid[0, 4].item(),
                                                "选中" if multi_sigmoid[0, 4] > 0.5 else "不选"))
    print()
    print("   正确：每个属性独立判断，可以选择多个（Fire 和 Ice）")
    print()
    
    # 如果错误地使用 softmax
    print("❌ 如果错误使用 softmax（多标签）：")
    multi_softmax = torch.softmax(multi_logits, dim=-1)
    print(f"   概率: {multi_softmax[0].tolist()}")
    print(f"   概率和: {multi_softmax[0].sum().item():.4f}")
    print("   问题：只能选一个类别，无法表示\"同时弱火和弱冰\"")
    print()
    
    print("=" * 70)
    print("总结")
    print("=" * 70)
    print("✓ 单标签属性（best_atk_spd, slow_eff, occurrence）→ softmax")
    print("✓ 多标签属性（weak, resist, special_eff）→ sigmoid")
    print("=" * 70)

if __name__ == '__main__':
    compare_activations()

