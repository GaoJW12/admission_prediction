"""
项目三配置文件
配置模型训练、数据处理等相关参数
"""

import torch
import os

class Config:
    # ==================== 数据路径 ====================
    # 项目一的数据文件路径
    DATA_DB_PATH = '../data/grad_admission.db'
    DATA_CSV_PATH = '../output/grad_admission_data.csv'
    
    # ==================== 项目三输出路径 ====================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    LOGS_DIR = os.path.join(BASE_DIR, 'logs')
    CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints')
    CHARTS_DIR = os.path.join(BASE_DIR, 'charts')
    
    # 模型保存路径
    MODEL_PATH = os.path.join(MODELS_DIR, 'admission_model.pth')
    BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_admission_model.pth')
    
    # ==================== 数据预处理参数 ====================
    # 数据集划分比例
    TRAIN_RATIO = 0.8
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    
    # 标签构建参数
    PASS_SCORE_THRESHOLD = 5  # 超过分数线多少分算通过
    PASS_PROBABILITY_SCALE = 0.1  # 概率缩放因子
    
    # 特征工程参数
    SCORE_MIN = 278  # 历史最低分
    SCORE_MAX = 350  # 历史最高分
    SCORE_MEAN = 308  # 历史平均分
    SCORE_STD = 18  # 历史标准差
    
    # ==================== 模型参数 ====================
    # 输入特征维度
    # [学生分数, 学校类型(3维), 专业类别(7维), 录取名额(归一化)]
    INPUT_DIM = 1 + 3 + 7 + 1  # 12 维
    
    # 隐藏层维度
    HIDDEN_DIMS = [64, 32, 16]
    
    # 输出维度 (录取概率)
    OUTPUT_DIM = 1
    
    # Dropout 概率
    DROPOUT_RATE = 0.3
    
    # ==================== 训练参数 ====================
    BATCH_SIZE = 32
    NUM_EPOCHS = 200
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # 学习率调度
    SCHEDULER_PATIENCE = 10  # 学习率降低的 patience
    SCHEDULER_FACTOR = 0.5  # 学习率降低因子
    
    # 早停参数
    EARLY_STOPPING_PATIENCE = 20  # 早停 patience
    EARLY_STOPPING_MIN_DELTA = 0.001  # 最小改善阈值
    
    # ==================== 模型评估参数 ====================
    # 概率阈值
    PROBABILITY_THRESHOLD = 0.5
    
    # 评估指标
    METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    # ==================== 推荐系统参数 ====================
    # 推荐数量
    TOP_N_RECOMMENDATIONS = 5
    
    # 推荐策略
    # 'conservative': 偏向低风险推荐
    # 'balanced': 平衡型推荐
    # 'aggressive': 偏向高分冲刺推荐
    RECOMMENDATION_STRATEGY = 'balanced'
    
    # ==================== 设备配置 ====================
    # 自动检测是否有 GPU
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 0  # Windows 下设置为 0 避免多进程问题
    
    # ==================== 日志配置 ====================
    LOG_LEVEL = 'INFO'
    LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # ==================== 可视化配置 ====================
    FIGURE_SIZE = (12, 6)
    DPI = 150
    CHART_STYLE = 'seaborn-v0_8'
    
    # 颜色方案
    COLORS = {
        'train': '#3498db',
        'val': '#e74c3c',
        'test': '#2ecc71',
        'pass': '#27ae60',
        'fail': '#c0392b'
    }
    
    # ==================== 其他 ====================
    RANDOM_SEED = 42  # 随机种子，保证可复现
    
    @classmethod
    def display_config(cls):
        """显示配置信息"""
        print("=" * 60)
        print("项目三配置信息")
        print("=" * 60)
        print(f"数据路径: {cls.DATA_CSV_PATH}")
        print(f"模型保存路径: {cls.MODEL_PATH}")
        print(f"设备: {cls.DEVICE}")
        print(f"输入维度: {cls.INPUT_DIM}")
        print(f"隐藏层维度: {cls.HIDDEN_DIMS}")
        print(f"批次大小: {cls.BATCH_SIZE}")
        print(f"训练轮数: {cls.NUM_EPOCHS}")
        print(f"学习率: {cls.LEARNING_RATE}")
        print(f"早停 patience: {cls.EARLY_STOPPING_PATIENCE}")
        print("=" * 60)


if __name__ == '__main__':
    Config.display_config()
