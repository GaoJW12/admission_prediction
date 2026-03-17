# 项目三：基于 PyTorch 的复试结果预测与智能推荐系统

> 基于项目一爬取的宁夏4所高校研究生复试数据，使用 PyTorch 构建深度学习模型，实现**复试通过概率预测**和**智能专业推荐**两大核心功能。

---

## 📋 目录

- [项目背景](#-项目背景)
- [核心功能](#-核心功能)
- [技术栈](#-技术栈)
- [项目结构](#-项目结构)
- [模型架构](#-模型架构)
- [模块详解](#-模块详解)
  - [config.py — 配置中心](#1-configpy--配置中心)
  - [data_processor.py — 数据预处理](#2-data_processorpy--数据预处理)
  - [model.py — 神经网络模型](#3-modelpy--神经网络模型)
  - [trainer.py — 模型训练器](#4-trainerpy--模型训练器)
  - [evaluator.py — 模型评估](#5-evaluatorpy--模型评估)
  - [predictor.py — 预测接口](#6-predictorpy--预测接口)
  - [main.py — 主程序](#7-mainpy--主程序)
- [快速开始](#-快速开始)
- [运行模式详解](#-运行模式详解)
- [特征工程详解](#-特征工程详解)
- [训练技术详解](#-训练技术详解)
- [评估指标说明](#-评估指标说明)
- [推荐系统详解](#-推荐系统详解)
- [输出文件说明](#-输出文件说明)
- [配置参数说明](#-配置参数说明)
- [常见问题](#-常见问题)
- [代码扩展指南](#-代码扩展指南)
- [与其他项目的关系](#-与其他项目的关系)

---

## 🎯 项目背景

本项目是三个子项目中的**第三个**，是整个系统的 AI 应用层。

**项目定位：** 在项目二统计分析的基础上，引入深度学习，将数据"用起来"——不仅告诉考生"历史数据是什么"，更直接告诉考生"你的分数，通过这个专业的概率是多少"。

**解决的核心问题：**

1. 考生知道自己的分数，但不知道能通过哪些专业 → **预测功能**
2. 考生希望找到最适合自己分数的学校和专业 → **推荐功能**

**技术定位：** 展示完整的 PyTorch 工业级深度学习开发流程，从数据预处理到模型部署全覆盖。

---

## ✨ 核心功能

### 功能一：复试通过概率预测

输入考生分数 + 目标学校 + 目标专业，输出复试通过概率：

```
输入：分数=320，学校=宁夏大学，专业=计算机科学与技术
输出：通过概率 = 78.5%，评级：良好
```

### 功能二：智能专业推荐

输入考生分数，系统自动推荐最适合的学校和专业组合：

```
输入：分数=315，策略=balanced
输出：
  1. 宁夏大学 - 软件工程: 通过率 82.3%, 分数线 310
  2. 北方民族大学 - 计算机技术: 通过率 76.1%, 分数线 305
  ...
```

### 功能三：批量预测

输入一组分数，批量对比同一专业在不同分数下的通过率变化。

---

## 🔧 技术栈

| 库            | 版本要求    | 用途        |
| ------------ | ------- | --------- |
| Python       | 3.7+    | 运行环境      |
| PyTorch      | ≥1.9.0  | 深度学习框架    |
| numpy        | ≥1.21.0 | 数值计算      |
| pandas       | ≥1.3.0  | 数据处理      |
| scikit-learn | ≥0.24.0 | 数据划分、评估指标 |
| matplotlib   | ≥3.4.0  | 可视化       |
| seaborn      | ≥0.11.0 | 高级图表      |

---

## 📁 项目结构

```
admission_prediction/
├── main.py                    # 主程序（支持4种运行模式）
│
├── config.py                  # 配置中心（所有参数统一管理）
├── data_processor.py          # 数据预处理（特征工程、数据集构建）
├── model.py                   # 神经网络模型定义（3种架构）
├── trainer.py                 # 模型训练器（早停、学习率调度）
├── evaluator.py               # 模型评估与可视化
├── predictor.py               # 预测接口（预测+推荐）
│
├── requirements.txt           # 依赖包列表
├── README.md                  # 项目说明（本文件）
├── PROJECT_OVERVIEW.md        # 项目概览
├── USAGE_GUIDE.md             # 使用指南
│
├── models/                    # 保存的模型文件（训练后生成）
│   ├── admission_model.pth        # 最终模型
│   └── best_admission_model.pth   # 验证集最佳模型
│
├── logs/                      # 训练日志（训练后生成）
│   ├── training_history.json      # 每个epoch的损失/准确率记录
│   └── evaluation_metrics.json    # 测试集评估结果
│
├── checkpoints/               # 训练检查点（训练过程生成）
│
└── charts/                    # 可视化图表（训练后生成）
    ├── training_history.png       # 训练曲线（损失+准确率+学习率）
    ├── confusion_matrix.png       # 混淆矩阵
    ├── roc_curve.png              # ROC曲线
    ├── precision_recall_curve.png # 精确率-召回率曲线
    └── prediction_distribution.png # 预测概率分布
```

---

## 🧠 模型架构

### 主模型：AdmissionPredictor（基础版）

```
输入层 (12维特征)
    │
    ▼
线性层(12→64) + BatchNorm1d(64) + ReLU + Dropout(0.3)
    │
    ▼
线性层(64→32) + BatchNorm1d(32) + ReLU + Dropout(0.3)
    │
    ▼
线性层(32→16) + BatchNorm1d(16) + ReLU + Dropout(0.3)
    │
    ▼
线性层(16→1)
    │
    ▼
Sigmoid
    │
    ▼
输出：通过概率 ∈ [0, 1]
```

**模型参数：** 约 7,000 个可训练参数

### 12维输入特征构成

| 维度编号 | 特征名称             | 编码方式         |
| ---- | ---------------- | ------------ |
| 1    | 学生分数             | 标准化（减均值除标准差） |
| 2    | 学校类型\_0（211/双一流） | One-Hot      |
| 3    | 学校类型\_1（省属重点）    | One-Hot      |
| 4    | 学校类型\_2（普通本科）    | One-Hot      |
| 5    | 学校类型\_3（国家民委直属）  | One-Hot      |
| 6    | 专业类别\_计算机类       | One-Hot      |
| 7    | 专业类别\_医学类        | One-Hot      |
| 8    | 专业类别\_工程类        | One-Hot      |
| 9    | 专业类别\_文史类        | One-Hot      |
| 10   | 专业类别\_经管类        | One-Hot      |
| 11   | 专业类别\_社科类        | One-Hot      |
| 12   | 录取名额（归一化）        | Min-Max归一化   |

### 三种模型架构对比

| 模型                         | 特点         | 隐藏层         | 参数量  | 适用场景      |
| -------------------------- | ---------- | ----------- | ---- | --------- |
| `AdmissionPredictor`       | 基础MLP      | [64,32,16]  | ~7K  | 默认使用，效果稳定 |
| `AdmissionPredictorV2`     | 注意力机制+残差连接 | [128,64,32] | ~20K | 需要更高精度时   |
| `AdmissionPredictorResNet` | 纯残差块堆叠     | 64×3块       | ~15K | 数据量更大时    |

---

## 🔍 模块详解

### 1. `config.py` — 配置中心

**职责：** 集中管理所有超参数、路径配置、设备配置，一处修改全局生效。

#### 类：`Config`（类变量，无需实例化）

```python
from config import Config

print(Config.DEVICE)          # 'cuda' 或 'cpu'（自动检测）
print(Config.LEARNING_RATE)   # 0.001
Config.display_config()       # 打印所有配置信息
```

#### 关键配置分组

**数据路径：**

```python
Config.DATA_DB_PATH  = '../data/grad_admission.db'
Config.DATA_CSV_PATH = '../output/grad_admission_data.csv'
```

**模型参数：**

```python
Config.INPUT_DIM    = 12       # 输入特征维度
Config.HIDDEN_DIMS  = [64, 32, 16]  # 隐藏层维度
Config.DROPOUT_RATE = 0.3      # Dropout概率
```

**训练参数：**

```python
Config.BATCH_SIZE    = 32      # 每批次样本数
Config.NUM_EPOCHS    = 200     # 最大训练轮数
Config.LEARNING_RATE = 0.001   # 初始学习率
Config.WEIGHT_DECAY  = 1e-4    # L2正则化系数
```

**早停参数：**

```python
Config.EARLY_STOPPING_PATIENCE  = 20    # 容忍多少个epoch无提升
Config.EARLY_STOPPING_MIN_DELTA = 0.001 # 最小改善阈值
```

**学习率调度：**

```python
Config.SCHEDULER_PATIENCE = 10   # 多少个epoch无改善则降低学习率
Config.SCHEDULER_FACTOR   = 0.5  # 学习率乘以此因子（×0.5 = 减半）
```

**设备自动检测：**

```python
Config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# Windows下 NUM_WORKERS=0，避免多进程问题
Config.NUM_WORKERS = 0
```

---

### 2. `data_processor.py` — 数据预处理

**职责：** 加载原始数据，构建特征工程，生成训练/验证/测试数据集。

#### 关键类

**`DataProcessor`** — 数据处理器

```python
processor = DataProcessor()
df = processor.load_data()                    # 加载CSV数据
processed_df = processor.engineer_features(df) # 特征工程
train_ds, val_ds, test_ds = processor.split_data()  # 划分数据集
train_loader, val_loader, test_loader = processor.create_data_loaders(
    train_ds, val_ds, test_ds
)
```

**`AdmissionDataset`** — PyTorch数据集

```python
# 继承自 torch.utils.data.Dataset
dataset = AdmissionDataset(features_array, labels_array)
# features_array: shape (N, 12), numpy float32
# labels_array: shape (N,), 通过概率 [0,1]
```

#### 特征工程核心逻辑

**步骤一：学校类型 One-Hot 编码**

```python
school_type_map = {
    '211/双一流': 0,
    '省属重点': 1,
    '普通本科': 2,
    '国家民委直属': 3
}
# 4维 one-hot 向量
```

**步骤二：专业类别关键词映射**

| 专业大类 | 匹配关键词                |
| ---- | -------------------- |
| 计算机类 | 计算机、软件、人工智能、电子信息     |
| 医学类  | 医学、临床、口腔、药学、护理、麻醉、康复 |
| 工程类  | 工程、机械、电气、自动化、土木      |
| 文史类  | 文学、语言、历史             |
| 经管类  | 经济、金融、会计、财务、管理、市场    |
| 社科类  | 法学、社会学、教育学           |
| 其他   | 以上均不匹配               |

**步骤三：录取名额 Min-Max 归一化**

```python
enrollment_normalized = (quota - quota.min()) / (quota.max() - quota.min())
```

**步骤四：模拟生成考生分数（关键！）**

由于真实数据中没有"考生分数"字段，采用**模拟扩充**策略：

```
每个专业生成 20 个模拟考生样本
考生分数 = 分数线 + 随机偏移量（-10 到 +20 分）
确保分数在 [Config.SCORE_MIN, Config.SCORE_MAX] 范围内
```

**步骤五：标签构建（Soft Label）**

使用 Sigmoid 函数将分数差转为通过概率（软标签）：

```python
score_diff = (student_score - score_line) / 0.1
probability = 1 / (1 + exp(-score_diff))
```

- 分数差 = 0 时，概率 = 0.5
- 分数差 > 0 时，概率 > 0.5（越高越大）
- 分数差 < 0 时，概率 < 0.5（越低越小）

#### 数据集划分比例

```
训练集：80%
验证集：10%  
测试集：10%
```

使用 `stratify` 参数确保训练/验证/测试集中通过/未通过的比例相同（分层采样）。

---

### 3. `model.py` — 神经网络模型

**职责：** 定义 PyTorch 神经网络模型，包含三种架构可选。

#### 主模型：`AdmissionPredictor`

```python
model = AdmissionPredictor(
    input_dim=12,
    hidden_dims=[64, 32, 16],
    dropout_rate=0.3
)
```

**权重初始化：** 使用 Xavier 正态初始化，适合 Sigmoid/Tanh 激活函数：

```python
nn.init.xavier_normal_(m.weight)
nn.init.constant_(m.bias, 0)
```

**前向传播：**

```python
def forward(self, x):
    x = self.network(x)   # 通过所有隐藏层
    x = self.sigmoid(x)   # 映射到 [0,1]
    return x
```

**推理方法（带 no_grad）：**

```python
def predict(self, x):
    self.eval()
    with torch.no_grad():
        return self.forward(x)
```

#### 改进版：`AdmissionPredictorV2`（注意力机制）

注意力机制核心：

```python
self.attention = nn.Sequential(
    nn.Linear(hidden_dims[0], hidden_dims[0] // 4),
    nn.ReLU(),
    nn.Linear(hidden_dims[0] // 4, hidden_dims[0]),
    nn.Sigmoid()
)

# 使用方式：让模型"注意"重要特征
attention_weights = self.attention(x)
x = x * attention_weights  # 逐元素加权
```

#### 残差版：`AdmissionPredictorResNet`

`ResidualBlock` 的核心：

```python
def forward(self, x):
    residual = self.shortcut(x)   # 跳跃连接
    out = self.fc1(x) → BN → ReLU → Dropout
    out = self.fc2(out) → BN
    out = out + residual          # 残差相加
    out = F.relu(out)
    return out
```

---

### 4. `trainer.py` — 模型训练器

**职责：** 封装完整的训练循环，包含早停、学习率调度、模型保存等功能。

#### 两个核心类

**`EarlyStopping`** — 早停机制

```python
early_stopping = EarlyStopping(patience=20, min_delta=0.001)

# 每个epoch调用一次
if early_stopping(val_loss):
    print("早停触发，停止训练")
    break
```

早停判断逻辑：

```
如果 val_loss 改善 < min_delta
    → counter + 1
    → 如果 counter >= patience → 触发早停

如果 val_loss 有效改善
    → counter 重置为 0
    → 更新最佳loss
```

**`Trainer`** — 训练器主类

```python
trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    device=Config.DEVICE
)
history = trainer.train()  # 开始训练
```

#### 训练一个 Epoch 的流程

```python
def train_epoch(self):
    self.model.train()  # 开启训练模式（BatchNorm/Dropout生效）

    for features, labels in self.train_loader:
        features = features.to(self.device)
        labels = labels.to(self.device).unsqueeze(1)

        self.optimizer.zero_grad()     # 梯度清零
        outputs = self.model(features) # 前向传播
        loss = self.criterion(outputs, labels)  # 计算BCE Loss

        loss.backward()    # 反向传播
        self.optimizer.step()  # 更新权重
```

#### 验证的流程（与训练区别：no_grad + eval模式）

```python
def validate(self, loader):
    self.model.eval()  # 关闭 Dropout/BatchNorm 的训练行为

    with torch.no_grad():  # 不计算梯度，节省内存
        for features, labels in loader:
            outputs = self.model(features)
            ...
```

#### 模型保存格式（Checkpoint）

```python
checkpoint = {
    'model_state_dict': model.state_dict(),      # 模型权重
    'optimizer_state_dict': optimizer.state_dict(), # 优化器状态
    'config': {
        'input_dim': ...,
        'hidden_dims': ...,
        'dropout_rate': ...
    },
    'history': self.history  # 训练历史
}
torch.save(checkpoint, path)
```

#### 学习率自动调度

使用 `ReduceLROnPlateau`：

- 监控验证集损失
- 如果 10 个 epoch 内无改善 → 学习率 × 0.5
- 最终学习率：0.001 → 0.0005 → 0.00025 → ...

---

### 5. `evaluator.py` — 模型评估

**职责：** 在测试集上全面评估模型，生成5张评估图表。

#### 两个核心类

**`ModelEvaluator`** — 评估器

```python
evaluator = ModelEvaluator(model, device=Config.DEVICE)
metrics = evaluator.evaluate(test_loader)
# 同时生成4张评估图表
```

**`TrainingVisualizer`** — 训练过程可视化

```python
visualizer = TrainingVisualizer()
visualizer.plot_training_history(history)
# 生成4合1训练曲线图
```

#### 5张评估图表详解

| 图表文件                          | 内容                         | 读法                    |
| ----------------------------- | -------------------------- | --------------------- |
| `training_history.png`        | 训练损失曲线、准确率曲线、学习率曲线、损失准确率对比 | 训练集和验证集曲线应趋于收敛，差距不应太大 |
| `confusion_matrix.png`        | 预测结果的混淆矩阵热力图               | 对角线数值越大越好             |
| `roc_curve.png`               | ROC曲线+AUC值                 | 曲线越靠近左上角越好，AUC越接近1越好  |
| `precision_recall_curve.png`  | P-R曲线+最佳阈值标记               | 曲线面积越大越好              |
| `prediction_distribution.png` | 通过/未通过样本的概率分布对比            | 两类分布分离越明显越好           |

---

### 6. `predictor.py` — 预测接口

**职责：** 封装训练好的模型，提供用户友好的预测和推荐接口。

#### 数据类：`PredictionResult`

```python
@dataclass
class PredictionResult:
    school: str            # 学校名称
    major: str             # 专业名称
    student_score: float   # 考生分数
    score_line: float      # 专业分数线
    pass_probability: float # 预测通过概率
    is_recommended: bool = False         # 是否被推荐
    recommendation_reason: str = ""      # 推荐理由
```

#### 预测器：`AdmissionPredictor`

```python
predictor = AdmissionPredictor(
    model_path='models/best_admission_model.pth',  # 模型路径
    device='cpu'  # 设备
)
```

**初始化时自动完成：**

1. 加载训练好的模型权重
2. 加载数据处理器（用于特征构建）
3. 构建 `school_data` 和 `major_data` 索引字典

#### 核心方法

**`predict_probability()` — 单个预测**

```python
result = predictor.predict_probability(
    student_score=320,
    school='宁夏大学',
    major='计算机科学与技术'
)
print(f"通过概率: {result.pass_probability:.1%}")
predictor.print_prediction(result)  # 格式化输出
```

特征构建流程：

```
1. 在 major_data 字典中查找 (school, major) 对应的数据行
2. 替换该行的 student_score 为输入分数
3. 调用 data_processor.build_features() 构建12维特征
4. 转为 Tensor → 送入模型 → 得到概率
```

**`recommend_majors()` — 智能推荐**

```python
recommendations = predictor.recommend_majors(
    student_score=315,
    school=None,     # None表示推荐所有学校
    top_n=5,
    strategy='balanced'  # 'conservative' / 'balanced' / 'aggressive'
)
predictor.print_recommendations(recommendations)
```

三种推荐策略的排序逻辑：

| 策略                 | 排序依据                        | 适合人群      |
| ------------------ | --------------------------- | --------- |
| `conservative`（保守） | 按通过概率从高到低                   | 求稳，优先保证录取 |
| `balanced`（平衡）     | 综合得分 = 通过率×0.7 + 专业质量权重×0.3 | 兼顾稳妥和质量   |
| `aggressive`（激进）   | 按分数线从高到低                    | 冲击高质量院校   |

**`predict_batch()` — 批量预测**

```python
scores = [300, 310, 320, 330, 340]
results = predictor.predict_batch(
    student_scores=scores,
    school='宁夏大学',
    major='计算机科学与技术'
)
for res in results:
    print(f"分数 {res.student_score}: {res.pass_probability:.1%}")
```

---

### 7. `main.py` — 主程序

**职责：** 提供命令行接口，支持4种运行模式。

```bash
python main.py --mode train      # 模式一：训练
python main.py --mode evaluate   # 模式二：评估
python main.py --mode predict    # 模式三：预测演示
python main.py --mode demo       # 模式四：完整演示
```

---

## 🚀 快速开始

### 前置条件

确保项目一已运行，存在以下文件之一：

- `../output/grad_admission_data.csv` ✅（推荐）
- `../data/grad_admission.db`

### 安装依赖

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install torch numpy pandas scikit-learn matplotlib seaborn
```

### 运行步骤

#### 第一步：训练模型

```bash
cd admission_prediction
python main.py --mode train
```

训练过程输出示例：

```
============================================================
开始训练模型
============================================================
设备: cpu
训练轮数: 200
批次大小: 32
学习率: 0.001
早停 patience: 20
============================================================

Epoch [1/200] (0.5s)
  训练集 - 损失: 0.3245, 准确率: 0.8125
  验证集 - 损失: 0.3012, 准确率: 0.8333
  ✓ 保存最佳模型 (val_loss: 0.3012)
  学习率: 0.001000
...
早停触发，停止训练！
最佳验证损失: 0.1823
```

#### 第二步：评估模型

```bash
python main.py --mode evaluate --model_path models/best_admission_model.pth
```

输出示例：

```
============================================================
模型评估结果
============================================================
准确率 (Accuracy):  0.8752
精确率 (Precision): 0.8841
召回率 (Recall):    0.8613
F1 分数:           0.8725
AUC:               0.9234
============================================================
```

#### 第三步：预测演示

```bash
python main.py --mode predict
```

#### 第四步：查看结果

| 结果     | 位置                                |
| ------ | --------------------------------- |
| 训练好的模型 | `models/best_admission_model.pth` |
| 训练历史数据 | `logs/training_history.json`      |
| 评估指标数据 | `logs/evaluation_metrics.json`    |
| 训练曲线图  | `charts/training_history.png`     |
| 混淆矩阵   | `charts/confusion_matrix.png`     |
| ROC曲线  | `charts/roc_curve.png`            |

---

## 📈 运行模式详解

### 模式一：train（训练模式）

完整流程：

```
1. 数据加载（DataProcessor.load_data）
2. 特征工程（DataProcessor.engineer_features）
   - 编码学校类型（One-Hot）
   - 编码专业类别（关键词匹配+One-Hot）
   - 归一化录取名额
   - 模拟生成考生分数（每专业20个样本）
   - Sigmoid软标签构建
3. 数据集划分（8:1:1）
4. 模型初始化（AdmissionPredictor）
5. 训练循环（支持早停）
6. 生成训练曲线图
7. 在测试集上最终评估
8. 保存最佳模型
```

### 模式二：evaluate（评估模式）

需要指定模型路径：

```bash
python main.py --mode evaluate --model_path models/best_admission_model.pth
```

输出：5个评估指标 + 4张评估图表

### 模式三：predict（预测演示模式）

自动运行4个演示：

1. 单个预测：输入固定分数+学校+专业
2. 批量预测：对比 300-340 分的通过率变化
3. 智能推荐（balanced策略）
4. 交互式预测：从键盘输入分数实时推荐

### 模式四：demo（完整演示模式）

train + evaluate + predict 串行执行，适合完整展示。

---

## 🛠 特征工程详解

### 为什么要模拟生成考生分数？

原始数据只有"专业分数线"，没有"考生分数"。真实场景下，考生的分数是连续的，因此：

1. 在每个专业的分数线附近，**随机生成20个考生分数**（偏移-10到+20分）
2. 每个模拟考生配一个通过概率标签（用Sigmoid函数计算）
3. 这样从原始约50条数据，扩充到 50×20 = 约1000条训练样本

### 为什么用 Soft Label（软标签）而不是 Hard Label（硬标签）？

- **硬标签（0/1）**：超过分数线就是1，没超过就是0 → 分界太生硬
- **软标签（0.0~1.0）**：用Sigmoid平滑过渡 → 反映现实中"越高越稳"的特点

例如：分数线=310，考生分数=311，不是简单的"1.0通过"，而是"0.6的通过概率"。

### 特征标准化方式选择

| 特征   | 标准化方式               | 原因                         |
| ---- | ------------------- | -------------------------- |
| 学生分数 | Z-score标准化（减均值除标准差） | 分数是连续变量，Z-score保留分布形状      |
| 录取名额 | Min-Max归一化          | 将名额映射到[0,1]，与one-hot特征量纲一致 |
| 学校类型 | One-Hot             | 类别变量，避免数值大小引入错误序关系         |
| 专业类别 | One-Hot             | 同上                         |

---

## 🏋 训练技术详解

### 早停机制（Early Stopping）

**目的：** 防止过拟合，节省训练时间

**工作原理：**

```
设置 patience = 20（容忍20个epoch无改善）

每个epoch结束后：
  如果 val_loss 下降超过 min_delta → 重置计数器
  如果 val_loss 没有有效下降 → 计数器+1
  如果计数器 >= patience → 停止训练
```

**判断标准：**

```python
if score < self.best_score + self.min_delta:
    self.counter += 1
    if self.counter >= self.patience:
        self.early_stop = True  # 触发早停
```

### 学习率调度（ReduceLROnPlateau）

**目的：** 训练后期学习率过大会导致震荡，自动减小可稳定收敛

**工作原理：**

```
如果连续 10 个 epoch 验证损失没有改善
  → 学习率 × 0.5（减半）

初始学习率 → 第一次触发 → 减半 → 第二次触发 → 再减半 → ...
```

### 损失函数：BCE Loss（二元交叉熵）

```python
criterion = nn.BCELoss()
loss = -[y * log(p) + (1-y) * log(1-p)]
```

适用于二分类问题（通过/未通过），输出层配合Sigmoid使用。

### 优化器：Adam

```python
optimizer = optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4  # L2正则化，防止过拟合
)
```

Adam结合了动量和自适应学习率的优点，适合小数据集。

### 正则化策略

| 策略        | 实现方式                | 作用                 |
| --------- | ------------------- | ------------------ |
| Dropout   | `nn.Dropout(0.3)`   | 训练时随机丢弃30%神经元，防过拟合 |
| BatchNorm | `nn.BatchNorm1d`    | 稳定梯度，加速收敛          |
| L2正则化     | `weight_decay=1e-4` | 限制权重过大             |
| 早停        | `EarlyStopping`     | 避免训练过久导致过拟合        |

---

## 📊 评估指标说明

| 指标             | 含义             | 计算方式        | 越大越好     |
| -------------- | -------------- | ----------- | -------- |
| Accuracy（准确率）  | 预测正确的比例        | 正确数/总数      | ✅        |
| Precision（精确率） | 预测"通过"中真正通过的比例 | TP/(TP+FP)  | ✅        |
| Recall（召回率）    | 真正通过中被预测为通过的比例 | TP/(TP+FN)  | ✅        |
| F1 Score       | 精确率和召回率的调和平均   | 2×P×R/(P+R) | ✅        |
| AUC            | ROC曲线下面积       | 区分能力的综合指标   | ✅（最大1.0） |

### 混淆矩阵解读

```
               预测未通过    预测通过
真实未通过  [  TN（真负）    FP（假正）  ]
真实通过    [  FN（假负）    TP（真正）  ]

对角线（TN、TP）越大越好
```

### AUC 的含义

- AUC = 1.0：完美分类器
- AUC = 0.9+：优秀
- AUC = 0.8+：良好
- AUC = 0.7+：一般
- AUC ≤ 0.5：随机猜测水平

---

## 🤖 推荐系统详解

### 推荐流程

```
输入：考生分数 = 315，策略 = balanced，top_n = 5

1. 遍历所有（学校×专业）组合
2. 对每个组合，以 315 为考生分数调用 predict_probability()
3. 得到所有组合的预测结果列表
4. 根据策略排序：
   balanced → 综合得分 = 通过率×0.7 + 专业质量×0.3
5. 取前5个作为推荐结果
6. 为每个结果标注推荐理由
```

### 推荐结果标注规则

| 通过概率    | 推荐理由标注          |
| ------- | --------------- |
| ≥ 80%   | 高通过率（XX%），第N推荐  |
| 60%~80% | 中等通过率（XX%），第N推荐 |
| < 60%   | 冲刺选择，第N推荐       |

### balanced 策略的质量权重

```python
quality_weight = pred.score_line / 350.0
# 分数线越高的专业，quality_weight越大（认为质量越高）
# 综合得分 = 通过率×0.7 + quality_weight×0.3
```

---

## 📂 输出文件说明

### `models/best_admission_model.pth`

PyTorch checkpoint 文件，包含：

- `model_state_dict`：模型权重（最关键的部分）
- `optimizer_state_dict`：优化器状态（断点续训用）
- `config`：模型架构参数
- `history`：训练历史

加载方式：

```python
checkpoint = torch.load('models/best_admission_model.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
```

### `logs/training_history.json`

每个 epoch 的训练记录：

```json
{
  "train_loss": [0.324, 0.298, ...],
  "val_loss": [0.301, 0.278, ...],
  "train_acc": [0.812, 0.831, ...],
  "val_acc": [0.833, 0.847, ...],
  "learning_rate": [0.001, 0.001, ...]
}
```

### `logs/evaluation_metrics.json`

测试集最终评估结果：

```json
{
  "accuracy": 0.8752,
  "precision": 0.8841,
  "recall": 0.8613,
  "f1": 0.8725,
  "auc": 0.9234
}
```

---

## ⚙️ 配置参数说明

所有参数均在 `config.py` 中修改，常用调整项：

### 提高模型准确率

```python
Config.HIDDEN_DIMS = [128, 64, 32]  # 增大隐藏层（参数量增加）
Config.DROPOUT_RATE = 0.2           # 减少Dropout（数据够多时）
Config.LEARNING_RATE = 0.0005       # 降低学习率（更稳定收敛）
Config.NUM_EPOCHS = 500             # 增加训练轮数
```

### 加快训练速度

```python
Config.BATCH_SIZE = 64              # 增大批次大小
Config.EARLY_STOPPING_PATIENCE = 10 # 更快触发早停
Config.HIDDEN_DIMS = [32, 16, 8]    # 减小模型规模
```

### 调整数据生成

```python
# 在 data_processor.py 中修改：
samples_per_major = 50  # 每个专业生成更多样本（默认20）
```

---

## ❓ 常见问题

### Q1：报错 `FileNotFoundError: 数据文件不存在`

**原因：** 找不到项目一的输出文件

**解决：**

1. 先运行项目一：`cd .. && python main.py`

2. 或检查 `config.py` 中的路径是否正确：
   
   ```python
   Config.DATA_CSV_PATH = '../output/grad_admission_data.csv'
   ```

---

### Q2：报错 `ModuleNotFoundError: No module named 'torch'`

**解决：**

```bash
pip install torch torchvision
# 或访问 https://pytorch.org 选择对应版本
```

---

### Q3：预测时提示 `模型文件不存在`

**原因：** 尚未训练模型

**解决：** 先运行训练模式：

```bash
python main.py --mode train
```

---

### Q4：训练很慢没有 GPU 怎么办

**说明：** 本项目数据量小（约1000条），CPU 上训练通常 30 秒到 2 分钟内完成，不需要 GPU。

如果确实想使用 GPU：

```bash
# 安装 CUDA 版 PyTorch（按实际 CUDA 版本选择）
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

运行时 `Config.DEVICE` 会自动检测并使用 GPU。

---

### Q5：训练好的模型准确率很低

**可能原因及解决：**

1. 数据量太少 → 增加 `samples_per_major`（从20改为50）
2. 模型过拟合 → 增大 `DROPOUT_RATE`（0.3→0.5）
3. 学习率过高 → 减小 `LEARNING_RATE`（0.001→0.0001）
4. 训练不足 → 增大 `EARLY_STOPPING_PATIENCE`（20→50）

---

### Q6：想单独测试某个模块

```bash
python config.py         # 查看所有配置
python data_processor.py # 测试数据处理
python model.py          # 测试模型前向传播
python trainer.py        # 测试训练5个epoch
```

---

## 🔧 代码扩展指南

### 更换模型架构

在 `main.py` 的训练流程中替换模型：

```python
from model import AdmissionPredictorV2

model = AdmissionPredictorV2(
    input_dim=Config.INPUT_DIM,
    hidden_dims=[128, 64, 32],
    dropout_rate=Config.DROPOUT_RATE
)
```

### 添加新特征

在 `data_processor.py` 的 `build_features()` 方法中添加：

```python
def build_features(self, row):
    features = []

    # 现有特征...

    # 新增特征：分数与分数线的差值
    score_diff = (row['student_score'] - row['score_line']) / 50.0
    features.append(score_diff)

    return np.array(features, dtype=np.float32)
```

同时修改 `Config.INPUT_DIM = 13`。

### 导出为 ONNX 格式（跨平台部署）

```python
import torch.onnx

model.eval()
dummy_input = torch.randn(1, 12)
torch.onnx.export(model, dummy_input, 'model.onnx', 
                  input_names=['features'],
                  output_names=['probability'])
```

### 包装为 REST API

```python
from flask import Flask, request, jsonify

app = Flask(__name__)
predictor = AdmissionPredictor()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    result = predictor.predict_probability(
        student_score=data['score'],
        school=data['school'],
        major=data['major']
    )
    return jsonify({'probability': result.pass_probability})
```

---

## 🔗 与其他项目的关系

```
项目一（爬虫）
    │ 输出：CSV/SQLite 数据文件
    ▼
项目二（数据分析）
    │ 读取项目一数据 → 统计分析 → 图表报告
    │
项目三（AI预测）  ← 你在这里
    │ 读取项目一数据 → 特征工程 → 训练模型 → 预测推荐
    ▼
    输出：.pth 模型文件 + 预测接口
```

**项目一 → 项目三 的数据流：**

```
grad_admission_data.csv
    ↓ DataProcessor.load_data()
原始DataFrame（school, category, major, enrollment_quota, score_line）
    ↓ engineer_features()
特征工程（One-Hot编码 + 归一化 + 模拟扩充）
    ↓ split_data()
训练集/验证集/测试集
    ↓ Trainer.train()
训练好的模型
    ↓ AdmissionPredictor
预测结果 + 推荐列表
```
