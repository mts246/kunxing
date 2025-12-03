# 🎮 Monster Attribute Predictor

基于预训练语言模型的怪物属性预测系统。

## 📁 项目结构

```
infer/
├── 📚 documents/              # 所有项目文档
│   ├── README.md             # 文档目录说明
│   ├── QUICKSTART.md         # 快速开始指南
│   ├── OPTIMIZATION_SUMMARY.md  # 优化总结
│   ├── THRESHOLD_QUICKSTART.md  # 阈值优化快速指南
│   └── ...                   # 其他文档
│
├── 🔧 scripts/               # 工具和辅助脚本
│   ├── README.md             # 脚本说明
│   ├── analyze_*.py          # 数据分析工具
│   ├── test_*.py             # 测试脚本
│   ├── train_optimized.sh    # 优化训练脚本
│   └── ...                   # 其他工具
│
├── 💾 checkpoints/           # 模型检查点
├── 📊 data/                  # 数据文件
│
├── 🎯 核心文件               # 主要代码
│   ├── train.py              # 训练脚本
│   ├── model.py              # 模型定义
│   ├── dataset.py            # 数据集（原始）
│   ├── dataset_v2.py         # 数据集（优化）
│   ├── inference.py          # 推理
│   ├── evaluate.py           # 评估
│   ├── optimize_thresholds.py  # 阈值优化
│   ├── constraints.py        # 属性约束
│   └── requirements.txt      # 依赖包
│
└── 📖 README.md              # 本文件
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
# 使用优化配置训练（推荐）
bash scripts/train_optimized.sh

# 或基础训练
python train.py \
    --train_data data/train/rnd.json \
    --val_data data/val/rnd.json \
    --model_name allenai/longformer-base-4096
```

### 3. 优化阈值

训练完成后，优化多标签任务的预测阈值：

```bash
python optimize_thresholds.py
```

### 4. 评估模型

```bash
python evaluate.py \
    --model_path checkpoints/best_model.pt \
    --val_data data/val/rnd.json
```

### 5. 推理

```bash
python inference.py \
    --model_path checkpoints/best_model.pt \
    --description "Your text here..." \
    --monster_name "Dragon"
```

## 📊 当前性能

| 任务类型 | 属性 | 得分 | 状态 |
|---------|------|------|------|
| 单标签 | best_atk_spd | 82-86 | ✅ 优秀 |
| 单标签 | slow_eff | 78-80 | ✅ 优秀 |
| 单标签 | occurrence | 86-88 | ✅ 优秀 |
| 多标签 | weak | 30-35 | ⚠️ 改进中 |
| 多标签 | resist | 30-35 | ⚠️ 改进中 |
| 多标签 | special_eff | 20-25 | ⚠️ 改进中 |
| **平均** | | **57-60** | |

## 🎯 核心特性

### ✅ 已实现的优化

1. **激活函数修复**
   - 单标签属性使用 softmax
   - 多标签属性使用 sigmoid
   
2. **数据预处理优化**
   - 智能句子提取
   - 信噪比提升：13% → 70%+
   - 序列长度优化：1548 → ~400 tokens

3. **Prompt 增强**
   - 结构化任务描述
   - 明确单标签 vs 多标签
   - 完整属性说明

4. **阈值优化**
   - 自动搜索最优阈值
   - 预期提升 5-8 分

## 📚 文档

### 快速指南
- [`documents/QUICKSTART.md`](documents/QUICKSTART.md) - 快速开始
- [`documents/THRESHOLD_QUICKSTART.md`](documents/THRESHOLD_QUICKSTART.md) - 阈值优化快速指南
- [`documents/QUICKFIX_README.md`](documents/QUICKFIX_README.md) - 快速修复指南

### 完整文档
- [`documents/OPTIMIZATION_SUMMARY.md`](documents/OPTIMIZATION_SUMMARY.md) - 优化总结
- [`documents/FIXES_AND_OPTIMIZATIONS.md`](documents/FIXES_AND_OPTIMIZATIONS.md) - 完整优化说明
- [`documents/THRESHOLD_OPTIMIZATION_GUIDE.md`](documents/THRESHOLD_OPTIMIZATION_GUIDE.md) - 阈值优化完整指南

### 技术文档
- [`documents/IMPLEMENTATION_NOTES.md`](documents/IMPLEMENTATION_NOTES.md) - 实现细节
- [`documents/PROJECT_STRUCTURE.md`](documents/PROJECT_STRUCTURE.md) - 项目结构
- [`documents/MODEL_FIX_NOTES.md`](documents/MODEL_FIX_NOTES.md) - 模型修复说明

### 游戏规则
- [`documents/game_rule.md`](documents/game_rule.md) - 完整游戏规则

## 🔧 工具脚本

### 数据分析
```bash
# 分析数据质量
python scripts/analyze_data_quality.py

# 分析文本长度
python scripts/analyze_text_length.py
```

### 测试
```bash
# 测试优化数据集
python scripts/test_dataset_v2.py

# 测试增强 Prompt
python scripts/test_enhanced_prompt.py

# 测试完整流程
python scripts/test_pipeline.py
```

### 监控
```bash
# 查看训练进度
python scripts/view_training_info.py
```

## 🎯 多任务属性

模型预测 6 个属性：

| 属性 | 类型 | 可选值 | 说明 |
|------|------|--------|------|
| weak | 多标签 | Fire, Ice, Poison, Blunt, Lightning | 弱点 |
| resist | 多标签 | Fire, Ice, Poison, Blunt, Lightning | 抗性 |
| special_eff | 多标签 | Fire, Ice, Poison, Blunt, Lightning | 特殊效果 |
| best_atk_spd | 单标签 | Fast, Normal, Slow | 最佳攻击速度 |
| slow_eff | 单标签 | Resist, Normal, Weak | 减速效果 |
| occurrence | 单标签 | Single, Double, Triple, Sparse, Dense | 出现模式 |

## 🛠️ 开发

### 目录说明

- **`documents/`** - 所有项目文档，包括指南、说明和分析报告
- **`scripts/`** - 工具脚本，包括分析、测试和训练辅助脚本
- **`checkpoints/`** - 训练保存的模型检查点
- **`data/`** - 训练和验证数据

### 核心模块

- **`train.py`** - 训练入口
- **`model.py`** - 模型架构（Longformer + 多任务头）
- **`dataset_v2.py`** - 优化的数据集（推荐使用）
- **`dataset.py`** - 原始数据集
- **`inference.py`** - 推理接口
- **`evaluate.py`** - 评估工具
- **`optimize_thresholds.py`** - 阈值优化工具
- **`constraints.py`** - 属性约束处理

## 📈 性能提升路线图

| 阶段 | 优化 | 状态 | 提升 |
|------|------|------|------|
| 1 | 激活函数修复 | ✅ 完成 | 基准 |
| 2 | 数据预处理优化 | ✅ 完成 | +10-15 |
| 3 | Prompt 增强 | ✅ 完成 | +3-6 |
| 4 | 阈值优化 | ⏳ 待执行 | +5-8 |
| 5 | 损失权重调整 | 🔄 可选 | +2-4 |

## 🔗 相关链接

- [完整文档索引](documents/DOCS_INDEX.md)
- [变更日志](documents/CHANGELOG.md)
- [开发总结](documents/开发总结与技术决策.md)

## 📝 许可

MIT License

## 👥 贡献

欢迎提交 Issue 和 Pull Request！

---

**快速导航：**
- 🚀 [快速开始](documents/QUICKSTART.md)
- 📊 [优化总结](documents/OPTIMIZATION_SUMMARY.md)
- 🎯 [阈值优化](documents/THRESHOLD_QUICKSTART.md)
- 🔧 [工具脚本](scripts/README.md)
- 📚 [完整文档](documents/README.md)
