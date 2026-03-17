"""
数据预处理模块
负责加载项目一的数据、特征工程、构建训练数据集
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os
from typing import Tuple, Dict, List
import pickle

from config import Config


class DataProcessor:
    """数据处理器：负责数据加载、特征工程、标签构建"""
    
    def __init__(self):
        self.school_encoder = LabelEncoder()
        self.major_encoder = LabelEncoder()
        self.category_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
        # 编码映射（用于反向解码）
        self.school_mapping = {}
        self.major_mapping = {}
        self.category_mapping = {}
        
        # 原始数据
        self.raw_data = None
        self.processed_data = None
        
        # 特征统计信息
        self.feature_stats = {}
    
    def load_data(self, data_path: str = None) -> pd.DataFrame:
        """
        从项目一加载数据
        
        Args:
            data_path: 数据文件路径（CSV）
        
        Returns:
            原始数据 DataFrame
        """
        if data_path is None:
            data_path = Config.DATA_CSV_PATH
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
        
        self.raw_data = pd.read_csv(data_path)
        print(f"✓ 加载数据成功: {len(self.raw_data)} 条记录")
        print(f"  学校数: {self.raw_data['school'].nunique()}")
        print(f"  专业数: {self.raw_data['major'].nunique()}")
        
        return self.raw_data
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        特征工程：构建模型输入特征
        
        特征包括：
        1. 学生分数（模拟生成的考生分数）
        2. 学校类型（one-hot 编码）
        3. 专业类别（one-hot 编码）
        4. 录取名额（归一化）
        
        Args:
            df: 原始数据
        
        Returns:
            处理后的数据
        """
        print("\n开始特征工程...")
        
        # 创建副本
        data = df.copy()
        
        # ========== 特征 1: 学校类型编码 ==========
        # 211/双一流=0, 省属重点=1, 普通本科=2, 国家民委直属=3
        school_type_map = {
            '211/双一流': 0,
            '省属重点': 1,
            '普通本科': 2,
            '国家民委直属': 3
        }
        data['school_type_encoded'] = data['category'].map(school_type_map)
        
        # One-hot 编码学校类型
        for i in range(4):
            data[f'school_type_{i}'] = (data['school_type_encoded'] == i).astype(int)
        
        # ========== 特征 2: 专业类别编码 ==========
        # 根据专业名称推断类别
        def get_major_category(major_name):
            """根据专业名称推断类别"""
            major_lower = major_name.lower()
            
            if any(kw in major_lower for kw in ['计算机', '软件', '人工智能', '电子信息']):
                return '计算机类'
            elif any(kw in major_lower for kw in ['医学', '临床', '口腔', '药学', '护理', '麻醉', '康复']):
                return '医学类'
            elif any(kw in major_lower for kw in ['工程', '机械', '电气', '自动化', '土木']):
                return '工程类'
            elif any(kw in major_lower for kw in ['文学', '语言', '历史']):
                return '文史类'
            elif any(kw in major_lower for kw in ['经济', '金融', '会计', '财务', '管理', '市场']):
                return '经管类'
            elif any(kw in major_lower for kw in ['法学', '社会学', '教育学']):
                return '社科类'
            else:
                return '其他'
        
        data['major_category'] = data['major'].apply(get_major_category)
        
        # One-hot 编码专业类别
        major_categories = ['计算机类', '医学类', '工程类', '文史类', '经管类', '社科类', '其他']
        for cat in major_categories:
            data[f'category_{cat}'] = (data['major_category'] == cat).astype(int)
        
        # ========== 特征 3: 录取名额归一化 ==========
        data['enrollment_normalized'] = (data['enrollment_quota'] - data['enrollment_quota'].min()) / \
                                        (data['enrollment_quota'].max() - data['enrollment_quota'].min())
        
        # ========== 模拟生成考生分数 ==========
        # 为了构建训练数据，我们需要生成"考生分数"特征
        # 策略：在每个专业分数线附近生成多个模拟考生分数
        np.random.seed(Config.RANDOM_SEED)
        
        samples_per_major = 20  # 每个专业生成 20 个样本
        expanded_data = []
        
        for _, row in data.iterrows():
            score_line = row['score_line']
            
            # 生成不同分数段的考生
            for i in range(samples_per_major):
                # 在分数线附近生成分数（-10 到 +20 分）
                offset = np.random.randint(-10, 21)
                student_score = score_line + offset
                
                # 确保分数在合理范围内
                student_score = max(Config.SCORE_MIN, min(Config.SCORE_MAX, student_score))
                
                new_row = row.copy()
                new_row['student_score'] = student_score
                
                # 计算是否通过（标签）
                # 规则：超过分数线一定分数算通过
                score_diff = student_score - score_line
                if score_diff >= Config.PASS_SCORE_THRESHOLD:
                    new_row['is_pass'] = 1
                else:
                    new_row['is_pass'] = 0
                
                expanded_data.append(new_row)
        
        self.processed_data = pd.DataFrame(expanded_data)
        
        # 计算通过概率（用于软标签）
        # 使用 sigmoid 函数将分数差转换为概率
        self.processed_data['pass_probability'] = self._score_to_probability(
            self.processed_data['student_score'],
            self.processed_data['score_line']
        )
        
        print(f"✓ 特征工程完成")
        print(f"  生成样本数: {len(self.processed_data)}")
        print(f"  特征维度: 12")
        print(f"  通过率: {self.processed_data['is_pass'].mean():.2%}")
        
        return self.processed_data
    
    def _score_to_probability(self, student_score: pd.Series, score_line: pd.Series) -> pd.Series:
        """
        将分数差转换为通过概率
        
        使用 sigmoid 函数：
        - 分数差 = 0 时，概率 = 0.5
        - 分数差 > 0 时，概率 > 0.5
        - 分数差 < 0 时，概率 < 0.5
        
        Args:
            student_score: 考生分数
            score_line: 分数线
        
        Returns:
            通过概率
        """
        score_diff = (student_score - score_line) / Config.PASS_PROBABILITY_SCALE
        probability = 1 / (1 + np.exp(-score_diff))
        return probability
    
    def build_features(self, row: pd.Series) -> np.ndarray:
        """
        构建单条样本的特征向量
        
        特征向量：12维
        [学生分数, 学校类型_0, 学校类型_1, 学校类型_2, 学校类型_3, 
         专业类别_0, ..., 专业类别_6, 录取名额归一化]
        
        Args:
            row: 数据行
        
        Returns:
            特征向量 (12维)
        """
        features = []
        
        # 特征 1: 学生分数（标准化）
        score_norm = (row['student_score'] - Config.SCORE_MEAN) / Config.SCORE_STD
        features.append(score_norm)
        
        # 特征 2-5: 学校类型 one-hot (4维)
        for i in range(4):
            features.append(row.get(f'school_type_{i}', 0))
        
        # 特征 6-12: 专业类别 one-hot (7维)
        major_categories = ['计算机类', '医学类', '工程类', '文史类', '经管类', '社科类', '其他']
        for cat in major_categories:
            features.append(row.get(f'category_{cat}', 0))
        
        # 特征 13: 录取名额归一化
        features.append(row['enrollment_normalized'])
        
        return np.array(features, dtype=np.float32)
    
    def split_data(self, df: pd.DataFrame = None) -> Tuple[Dataset, Dataset, Dataset]:
        """
        划分训练集、验证集、测试集
        
        Args:
            df: 处理后的数据
        
        Returns:
            (train_dataset, val_dataset, test_dataset)
        """
        if df is None:
            df = self.processed_data
        
        # 提取特征和标签
        features = np.array([self.build_features(row) for _, row in df.iterrows()])
        labels = df['pass_probability'].values
        
        # 划分训练集和临时集
        X_train, X_temp, y_train, y_temp = train_test_split(
            features, labels,
            test_size=(Config.VAL_RATIO + Config.TEST_RATIO),
            random_state=Config.RANDOM_SEED,
            stratify=labels.round(0).astype(int)  # 使用硬标签进行分层采样
        )
        
        # 划分验证集和测试集
        val_ratio = Config.VAL_RATIO / (Config.VAL_RATIO + Config.TEST_RATIO)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_ratio),
            random_state=Config.RANDOM_SEED,
            stratify=y_temp.round(0).astype(int)
        )
        
        # 创建 PyTorch 数据集
        train_dataset = AdmissionDataset(X_train, y_train)
        val_dataset = AdmissionDataset(X_val, y_val)
        test_dataset = AdmissionDataset(X_test, y_test)
        
        print(f"\n✓ 数据集划分完成")
        print(f"  训练集: {len(train_dataset)} 样本")
        print(f"  验证集: {len(val_dataset)} 样本")
        print(f"  测试集: {len(test_dataset)} 样本")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_data_loaders(self, train_dataset, val_dataset, test_dataset) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        创建数据加载器
        
        Args:
            train_dataset: 训练集
            val_dataset: 验证集
            test_dataset: 测试集
        
        Returns:
            (train_loader, val_loader, test_loader)
        """
        train_loader = DataLoader(
            train_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True if Config.DEVICE == 'cuda' else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True if Config.DEVICE == 'cuda' else False
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=True if Config.DEVICE == 'cuda' else False
        )
        
        return train_loader, val_loader, test_loader
    
    def get_metadata(self) -> Dict:
        """
        获取元数据信息
        
        Returns:
            元数据字典
        """
        if self.processed_data is None:
            return {}
        
        return {
            'school_names': self.processed_data['school'].unique().tolist(),
            'major_names': self.processed_data['major'].unique().tolist(),
            'categories': self.processed_data['category'].unique().tolist(),
            'major_categories': self.processed_data['major_category'].unique().tolist(),
            'score_range': (self.processed_data['student_score'].min(), self.processed_data['student_score'].max()),
            'pass_rate': self.processed_data['is_pass'].mean()
        }


class AdmissionDataset(Dataset):
    """研究生录取数据集"""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        初始化数据集
        
        Args:
            features: 特征数组 (N, 12)
            labels: 标签数组 (N,)
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        
        assert len(self.features) == len(self.labels), "特征和标签数量不匹配"
    
    def __len__(self) -> int:
        return len(self.features)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


if __name__ == '__main__':
    # 测试数据预处理
    processor = DataProcessor()
    
    # 加载数据
    df = processor.load_data()
    print(f"\n原始数据列: {df.columns.tolist()}")
    
    # 特征工程
    processed_df = processor.engineer_features(df)
    print(f"\n处理后数据列: {processed_df.columns.tolist()}")
    
    # 划分数据集
    train_dataset, val_dataset, test_dataset = processor.split_data()
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = processor.create_data_loaders(
        train_dataset, val_dataset, test_dataset
    )
    
    print(f"\n批次数量:")
    print(f"  训练集: {len(train_loader)} 批次")
    print(f"  验证集: {len(val_loader)} 批次")
    print(f"  测试集: {len(test_loader)} 批次")
    
    # 查看一个批次的数据
    for features, labels in train_loader:
        print(f"\n一个批次的形状:")
        print(f"  特征: {features.shape}")
        print(f"  标签: {labels.shape}")
        print(f"  特征值范围: [{features.min():.2f}, {features.max():.2f}]")
        print(f"  标签值范围: [{labels.min():.2f}, {labels.max():.2f}]")
        break
