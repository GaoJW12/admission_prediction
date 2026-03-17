# 项目三：基于 PyTorch 的复试结果预测系统 - 项目总结

## 项目概述

项目三是一个完整的深度学习应用项目，基于 PyTorch 框架构建了研究生复试录取预测和智能推荐系统。项目包含两个核心功能：

1. **功能 1**：输入考生分数、报考学校/专业，预测复试通过概率
2. **功能 2**：基于考生分数，智能推荐适配的高校/专业（复试成功率高）

## 文件夹位置

**项目三所有文件位于：**

```
../20260313173732/admission_prediction/
```

## 项目结构

```
admission_prediction/
├── config.py                  # 配置文件（超参数、路径）
├── data_processor.py          # 数据预处理模块
├── model.py                   # PyTorch 神经网络模型
├── trainer.py                 # 训练器（GPU 加速、早停）
├── evaluator.py               # 模型评估和可视化
├── predictor.py               # 预测接口（功能 1 & 2）
├── main.py                    # 主程序
├── requirements.txt            # 依赖包列表
├── README.md                  # 项目说明文档
├── USAGE_GUIDE.md             # 使用指南
├── PROJECT_OVERVIEW.md        # 本文件
├── models/                    # 模型保存目录
│   ├── admission_model.pth
│   └── best_admission_model.pth
├── logs/                      # 训练日志目录
│   ├── training_history.json
│   └── evaluation_metrics.json
├── checkpoints/               # 训练检查点目录
└── charts/                    # 可视化图表目录
    ├── training_history.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    ├── precision_recall_curve.png
    └── prediction_distribution.png
```

## 核心模块说明

### 1. config.py - 配置文件

包含所有超参数和路径配置：

- 数据路径（项目一的数据）
- 模型参数（输入维度、隐藏层维度、Dropout）
- 训练参数（批次大小、学习率、早停参数）
- 设备配置（自动检测 GPU）
- 可视化配置（图表样式、颜色）

### 2. data_processor.py - 数据预处理

**功能：**

- 从项目一加载数据
- 特征工程（构建 12 维特征向量）
  - 学生分数（标准化）
  - 学校类型（one-hot 编码，4 维）
  - 专业类别（one-hot 编码，7 维）
  - 录取名额（归一化）
- 数据集划分（训练 80%、验证 10%、测试 10%）
- 创建 PyTorch DataLoader

**关键技术：**

- 自动推断专业类别
- 模拟生成考生分数
- 使用 sigmoid 函数计算通过概率
- 分层采样保持数据平衡

### 3. model.py - 神经网络模型

**模型架构：**

```
输入层 (12维)
  ↓
隐藏层 1 (64维) + BatchNorm + ReLU + Dropout
  ↓
隐藏层 2 (32维) + BatchNorm + ReLU + Dropout
  ↓
隐藏层 3 (16维) + BatchNorm + ReLU + Dropout
  ↓
输出层 (1维) + Sigmoid
  ↓
输出：通过概率 [0, 1]
```

**提供的模型：**

- `AdmissionPredictor`：基础模型
- `AdmissionPredictorV2`：改进版（注意力机制 + LeakyReLU）
- `AdmissionPredictorResNet`：ResNet 架构

**模型特点：**

- 约 7,000 个可训练参数
- BatchNorm 加速训练
- Dropout 防止过拟合
- Xavier 初始化

### 4. trainer.py - 训练器

**功能：**

- 模型训练（支持 GPU 加速）
- 验证和测试
- 早停机制（防止过拟合）
- 学习率调度（ReduceLROnPlateau）
- 模型保存（保存最佳模型）
- 训练历史记录

**关键技术：**

- GPU/CPU 自动切换
- 早停：验证损失连续 20 轮不下降则停止
- 学习率调度：验证损失 10 轮不下降则降低学习率
- 模型检查点：自动保存验证集损失最低的模型

### 5. evaluator.py - 模型评估

**评估指标：**

- 准确率 (Accuracy)
- 精确率 (Precision)
- 召回率 (Recall)
- F1 分数
- AUC

**可视化图表：**

1. 训练历史曲线（损失、准确率、学习率）
2. 混淆矩阵
3. ROC 曲线
4. 精确率-召回率曲线
5. 预测概率分布

### 6. predictor.py - 预测接口

**功能 1：单个预测**

```python
result = predictor.predict_probability(
    student_score=320,
    school='宁夏大学',
    major='计算机科学与技术'
)
# 返回：通过概率、评级等
```

**功能 2：智能推荐**

```python
recommendations = predictor.recommend_majors(
    student_score=315,
    school=None,  # 推荐所有学校
    top_n=5,
    strategy='balanced'  # 保守型/平衡型/激进型
)
# 返回：推荐的专业列表（按通过率排序）
```

**推荐策略：**

- `conservative`：保守型，优先推荐高通过率的专业
- `balanced`：平衡型，综合考虑通过率和专业质量
- `aggressive`：激进型，优先推荐高质量专业（可能通过率较低）

### 7. main.py - 主程序

提供四种运行模式：

1. **train**：训练模型
2. **evaluate**：评估模型
3. **predict**：预测演示
4. **demo**：完整演示（训练 + 预测）

## 使用方法

### 快速开始

```bash
# 1. 进入项目目录
cd admission_prediction

# 2. 安装依赖
pip install -r requirements.txt

# 3. 训练模型
python main.py --mode train

# 4. 预测演示
python main.py --mode predict
```

### 命令行参数

```bash
# 训练模式
python main.py --mode train

# 评估模式
python main.py --mode evaluate --model_path models/best_admission_model.pth

# 预测模式
python main.py --mode predict

# 完整演示
python main.py --mode demo
```

## 技术亮点

### 1. 完整的 PyTorch 模型开发流程

✅ 数据预处理 → 模型构建 → 训练 → 评估 → 部署
✅ 每个环节都有完善的代码和文档

### 2. 高级训练技术

✅ **GPU 加速**：自动检测并使用 GPU
✅ **早停机制**：防止过拟合，自动停止训练
✅ **学习率调度**：动态调整学习率
✅ **模型检查点**：保存最佳模型
✅ **BatchNorm**：加速训练收敛

### 3. 智能推荐系统

✅ 三种推荐策略（保守型/平衡型/激进型）
✅ 基于分数和通过率的智能排序
✅ 支持跨学校推荐

### 4. 丰富的可视化

✅ 训练过程曲线（损失、准确率、学习率）
✅ 混淆矩阵
✅ ROC 曲线
✅ 精确率-召回率曲线
✅ 预测概率分布

### 5. 模块化设计

✅ 代码结构清晰，易于扩展
✅ 每个模块职责单一
✅ 支持自定义模型架构

## 与前两个项目的关系

```
项目一（爬虫）
  ↓ 生成数据（CSV/SQLite）
项目二（数据分析）
  ↓ 读取数据，统计分析
项目三（AI 预测）
  ↓ 读取数据，训练模型
智能推荐系统
```

- **项目一**：数据采集层，爬取录取数据
- **项目二**：数据分析层，统计分析和可视化
- **项目三**：AI 应用层，预测和推荐

三个项目相互独立但数据上有依赖关系，形成完整的**数据工程 + 数据分析 + 机器学习**的技术栈。

## 总结

项目三是一个完整的深度学习应用项目，展示了从数据预处理到模型训练、评估、部署的完整流程。项目具有以下特点：

✅ **完整性**：涵盖数据预处理、模型构建、训练、评估、部署全流程
✅ **实用性**：实现两个核心功能（预测 + 推荐）
✅ **技术性**：使用 GPU 加速、早停、学习率调度等高级技术
✅ **可扩展性**：模块化设计，易于扩展和集成
✅ **可演示性**：提供丰富的可视化图表和交互式演示
