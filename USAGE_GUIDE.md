# 项目三使用指南

## 快速开始

### 第一步：安装依赖

```bash
cd admission_prediction
pip install -r requirements.txt
```

### 第二步：训练模型

```bash
python main.py --mode train
```

这将自动：

1. 加载项目一的数据
2. 数据预处理和特征工程
3. 训练神经网络模型（自动早停）
4. 生成评估图表
5. 保存最佳模型

### 第三步：预测演示

```bash
python main.py --mode predict
```

这将演示：

1. 单个预测：输入分数、学校、专业
2. 批量预测：比较不同分数段
3. 智能推荐：基于分数推荐专业
4. 交互式预测：实时输入分数

## 命令行参数

### 训练模式

```bash
python main.py --mode train
```

### 评估模式

```bash
python main.py --mode evaluate --model_path models/best_admission_model.pth
```

### 预测模式

```bash
python main.py --mode predict
```

### 完整演示

```bash
python main.py --mode demo
```

## 代码示例

### 示例 1：单个预测

```python
from predictor import AdmissionPredictor

# 创建预测器
predictor = AdmissionPredictor()

# 预测通过概率
result = predictor.predict_probability(
    student_score=320,
    school='宁夏大学',
    major='计算机科学与技术'
)

# 打印结果
predictor.print_prediction(result)
```

输出：

```
============================================================
复试通过概率预测结果
============================================================
学校:     宁夏大学
专业:     计算机科学与技术
考生分数: 320
分数线:   320
分差:     +0
通过概率: 52.3%
评级:     中等
============================================================
```

### 示例 2：智能推荐

```python
from predictor import AdmissionPredictor

predictor = AdmissionPredictor()

# 推荐专业（平衡型策略）
recommendations = predictor.recommend_majors(
    student_score=315,
    school=None,  # 推荐所有学校
    top_n=5,
    strategy='balanced'
)

# 打印推荐结果
predictor.print_recommendations(recommendations)
```

输出：

```
================================================================================
智能推荐结果（基于考生分数 315）
================================================================================
序号   学校            专业                 分数线    通过概率    推荐理由
--------------------------------------------------------------------------------
1      宁夏大学        计算机科学与技术    320      45.2%      中等通过率 (45.2%)，第 1 推荐
2      宁夏医科大学    临床医学            320      48.7%      中等通过率 (48.7%)，第 2 推荐
3      北方民族大学    计算机科学与技术    305      68.9%      中等通过率 (68.9%)，第 3 推荐
...
================================================================================
```

### 示例 3：批量预测

```python
from predictor import AdmissionPredictor

predictor = AdmissionPredictor()

# 批量预测
scores = [300, 310, 320, 330, 340]
results = predictor.predict_batch(
    student_scores=scores,
    school='宁夏大学',
    major='计算机科学与技术'
)

# 打印结果
for res in results:
    print(f"分数 {res.student_score}: "
          f"通过率 {res.pass_probability:.1%}")
```

输出：

```
分数 300: 通过率 12.3%
分数 310: 通过率 32.5%
分数 320: 通过率 52.3%
分数 330: 通过率 71.8%
分数 340: 通过率 86.4%
```

## 配置说明

主要配置参数在 `config.py` 中：

### 模型配置

```python
INPUT_DIM = 12               # 输入特征维度
HIDDEN_DIMS = [64, 32, 16]    # 隐藏层维度
DROPOUT_RATE = 0.3            # Dropout 概率
```

### 训练配置

```python
BATCH_SIZE = 32              # 批次大小
NUM_EPOCHS = 200             # 最大训练轮数
LEARNING_RATE = 0.001        # 学习率
EARLY_STOPPING_PATIENCE = 20  # 早停 patience
```

### 推荐配置

```python
TOP_N_RECOMMENDATIONS = 5    # 推荐数量
RECOMMENDATION_STRATEGY = 'balanced'  # 推荐策略
```

## 模型文件说明

训练完成后，会生成以下文件：

### 模型文件

- `models/admission_model.pth`：最终模型
- `models/best_admission_model.pth`：最佳模型（验证集损失最低）

### 日志文件

- `logs/training_history.json`：训练历史（损失、准确率、学习率）
- `logs/evaluation_metrics.json`：评估指标（准确率、精确率、召回率、F1、AUC）

### 图表文件

- `charts/training_history.png`：训练过程曲线
- `charts/confusion_matrix.png`：混淆矩阵
- `charts/roc_curve.png`：ROC 曲线
- `charts/precision_recall_curve.png`：精确率-召回率曲线
- `charts/prediction_distribution.png`：预测概率分布

## 常见问题

### Q1: 训练时显示 "CUDA out of memory" 怎么办？

A: 减小 BATCH_SIZE，例如改为 16 或 8。

### Q2: 如何使用其他模型架构？

A: 在 `main.py` 中修改模型创建代码：

```python
# 使用 V2 模型（带注意力机制）
from model import AdmissionPredictorV2
model = AdmissionPredictorV2(input_dim=Config.INPUT_DIM)

# 使用 ResNet 模型
from model import AdmissionPredictorResNet
model = AdmissionPredictorResNet(input_dim=Config.INPUT_DIM)
```

### Q3: 如何调整推荐策略？

A: 推荐策略有三种：

- `conservative`：保守型，优先高通过率
- `balanced`：平衡型，综合考虑
- `aggressive`：激进型，优先高质量专业

在代码中指定：

```python
recommendations = predictor.recommend_majors(
    student_score=315,
    strategy='aggressive'  # 改为其他策略
)
```

### Q4: 如何加载已训练的模型？

A:

```python
from model import AdmissionPredictor
from config import Config
import torch

# 创建模型
model = AdmissionPredictor()

# 加载权重
checkpoint = torch.load(Config.BEST_MODEL_PATH)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

## 性能优化建议

### 训练优化

1. 使用 GPU 加速：确保 PyTorch 支持 CUDA
2. 调整批次大小：根据显存大小调整 BATCH_SIZE
3. 使用数据增强：在 `data_processor.py` 中添加数据增强逻辑

### 推理优化

1. 批量预测：使用 `predict_batch` 而不是循环调用 `predict_probability`
2. 模型量化：使用 `torch.quantization` 减小模型大小
3. ONNX 导出：将模型导出为 ONNX 格式用于部署

## 扩展功能

### 添加新的特征

在 `data_processor.py` 中的 `build_features` 方法中添加：

```python
def build_features(self, row: pd.Series) -> np.ndarray:
    features = []

    # 现有特征...

    # 添加新特征
    new_feature = row['your_new_feature']
    features.append(new_feature)

    return np.array(features, dtype=np.float32)
```

### 添加新的推荐策略

在 `predictor.py` 中的 `recommend_majors` 方法中添加：

```python
elif strategy == 'your_custom_strategy':
    # 自定义推荐逻辑
    predictions.sort(key=lambda x: your_custom_function(x))
```

### 添加新的模型架构

在 `model.py` 中创建新的模型类：

```python
class YourCustomModel(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        # 定义你的模型架构
        pass

    def forward(self, x):
        # 前向传播
        pass
```

## 项目集成

可以将预测器集成到 Web 应用或 API 中：

### Flask API 示例

```python
from flask import Flask, request, jsonify
from predictor import AdmissionPredictor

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
    return jsonify({
        'probability': result.pass_probability,
        'is_pass': result.pass_probability >= 0.5
    })

if __name__ == '__main__':
    app.run(port=5000)
```

调用示例：

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"score": 320, "school": "宁夏大学", "major": "计算机科学与技术"}'
```

## 总结

项目三提供了一个完整的深度学习解决方案，从数据预处理到模型训练、评估、预测和推荐。通过模块化设计，可以轻松扩展和集成到其他系统中。
