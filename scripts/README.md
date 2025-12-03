# 🔧 工具脚本

本目录包含各种分析、测试和训练脚本。

## 📊 分析工具

### 数据质量分析
- `analyze_data_quality.py` - 分析数据质量和信噪比
- `analyze_text_length.py` - 分析文本长度统计
- `analyze_single_description.py` - 分析单个描述长度
- `quick_analyze_length.py` - 快速长度分析

### 数据检查
- `check_empty_labels.py` - 检查空标签
- `check_val2_labels.py` - 检查验证集标签

## 🧪 测试工具

- `test_dataset_v2.py` - 测试优化后的数据集
- `test_enhanced_prompt.py` - 测试增强的 Prompt
- `test_model_fix.py` - 测试模型修复
- `test_pipeline.py` - 测试完整流程
- `compare_fix.py` - 对比修复前后

## 📈 监控工具

- `view_training_info.py` - 查看训练信息和进度

## 🚀 训练脚本

- `run_training.sh` - 基础训练脚本
- `train_optimized.sh` - 优化训练脚本（推荐）
- `retrain_fixed_model.sh` - 重新训练修复后的模型

## 💾 备份

- `backup_train.py` - train.py 的备份

## 使用方法

### 分析数据质量
```bash
python analyze_data_quality.py
```

### 测试新数据集
```bash
python test_dataset_v2.py
```

### 开始训练
```bash
bash train_optimized.sh
```

### 查看训练进度
```bash
python view_training_info.py
```
