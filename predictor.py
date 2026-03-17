"""
预测接口模块
实现复试通过概率预测和智能推荐功能
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from config import Config
from model import AdmissionPredictor
from data_processor import DataProcessor


@dataclass
class PredictionResult:
    """预测结果"""
    school: str
    major: str
    student_score: float
    score_line: float
    pass_probability: float
    is_recommended: bool = False
    recommendation_reason: str = ""


class AdmissionPredictor:
    """研究生录取预测器"""
    
    def __init__(self, model_path: str = None, device: str = None):
        """
        初始化预测器
        
        Args:
            model_path: 模型路径
            device: 设备
        """
        self.config = Config
        self.device = device if device else self.config.DEVICE
        self.model_path = model_path if model_path else self.config.BEST_MODEL_PATH
        
        # 加载模型
        self.model = None
        self.model = self._load_model()
        
        # 加载数据处理器
        self.data_processor = DataProcessor()
        self.raw_data = self.data_processor.load_data()
        self.processed_data = self.data_processor.engineer_features(self.raw_data)
        
        # 构建特征映射
        self._build_feature_mapping()
        
        print(f"✓ 预测器初始化完成")
        print(f"  模型路径: {self.model_path}")
        print(f"  设备: {self.device}")
        print(f"  学校数: {len(self.school_data)}")
        print(f"  专业数: {len(self.major_data)}")
    
    def _load_model(self):
        """加载训练好的模型"""
        if not self.model_path or not os.path.exists(self.model_path):
            print(f"警告: 模型文件不存在 {self.model_path}")
            print("请先运行训练脚本训练模型")
            return None
        
        # 创建模型实例
        model = AdmissionPredictor(
            input_dim=self.config.INPUT_DIM,
            hidden_dims=self.config.HIDDEN_DIMS,
            dropout_rate=self.config.DROPOUT_RATE
        )
        
        # 加载权重
        checkpoint = torch.load(self.model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        
        print(f"✓ 模型加载成功")
        return model
    
    def _build_feature_mapping(self):
        """构建特征映射"""
        # 按学校分组数据
        self.school_data = {}
        for school in self.processed_data['school'].unique():
            school_df = self.processed_data[self.processed_data['school'] == school]
            self.school_data[school] = school_df
        
        # 按专业分组数据
        self.major_data = {}
        for _, row in self.processed_data.iterrows():
            key = (row['school'], row['major'])
            self.major_data[key] = row
    
    def _build_features(self, student_score: float, school: str, 
                        major: str = None) -> np.ndarray:
        """
        构建特征向量
        
        Args:
            student_score: 学生分数
            school: 学校名称
            major: 专业名称（可选）
        
        Returns:
            特征向量 (12维)
        """
        # 查找对应的数据行
        if major:
            key = (school, major)
            if key in self.major_data:
                row = self.major_data[key]
            else:
                # 如果专业不存在，使用该学校第一个专业
                school_df = self.school_data[school]
                row = school_df.iloc[0].copy()
        else:
            # 如果只指定学校，使用该学校第一个专业
            school_df = self.school_data[school]
            row = school_df.iloc[0].copy()
        
        # 替换学生分数
        row['student_score'] = student_score
        
        # 构建特征
        features = self.data_processor.build_features(row)
        
        return features
    
    def predict_probability(self, student_score: float, school: str, 
                            major: str = None) -> PredictionResult:
        """
        预测复试通过概率
        
        功能 1：输入考生分数、报考学校/专业，预测复试通过概率
        
        Args:
            student_score: 学生分数
            school: 学校名称
            major: 专业名称（可选）
        
        Returns:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型未加载，请先训练模型")
        
        # 构建特征
        features = self._build_features(student_score, school, major)
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        # 预测
        with torch.no_grad():
            probability = self.model(features_tensor).item()
        
        # 获取分数线
        if major:
            key = (school, major)
            row = self.major_data[key]
        else:
            school_df = self.school_data[school]
            row = school_df.iloc[0]
        
        score_line = row['score_line']
        
        # 创建预测结果
        result = PredictionResult(
            school=school,
            major=major if major else row['major'],
            student_score=student_score,
            score_line=score_line,
            pass_probability=probability
        )
        
        return result
    
    def recommend_majors(self, student_score: float, 
                        school: str = None,
                        top_n: int = None,
                        strategy: str = None) -> List[PredictionResult]:
        """
        智能推荐专业
        
        功能 2：基于考生分数，推荐适配的高校/专业（复试成功率高）
        
        Args:
            student_score: 学生分数
            school: 学校名称（可选，如果为 None 则推荐所有学校）
            top_n: 推荐数量
            strategy: 推荐策略
                     - 'conservative': 保守型，推荐高通过率的专业
                     - 'balanced': 平衡型，推荐通过率和质量适中的专业
                     - 'aggressive': 激进型，推荐高质量专业（可能通过率较低）
        
        Returns:
            推荐结果列表
        """
        if self.model is None:
            raise ValueError("模型未加载，请先训练模型")
        
        if top_n is None:
            top_n = self.config.TOP_N_RECOMMENDATIONS
        
        if strategy is None:
            strategy = self.config.RECOMMENDATION_STRATEGY
        
        # 准备预测数据
        predictions = []
        
        # 确定要预测的学校和专业
        schools_to_predict = [school] if school else list(self.school_data.keys())
        
        for school_name in schools_to_predict:
            school_df = self.school_data[school_name]
            
            for _, row in school_df.iterrows():
                result = self.predict_probability(
                    student_score, school_name, row['major']
                )
                predictions.append(result)
        
        # 根据策略排序
        if strategy == 'conservative':
            # 保守型：优先推荐通过率高的
            predictions.sort(key=lambda x: x.pass_probability, reverse=True)
        elif strategy == 'balanced':
            # 平衡型：综合考虑通过率和分数线
            for pred in predictions:
                # 分数越高，权重越大
                quality_weight = pred.score_line / 350.0
                # 综合得分 = 通过率 * 0.7 + 质量权重 * 0.3
                pred.recommendation_score = (
                    pred.pass_probability * 0.7 + quality_weight * 0.3
                )
            predictions.sort(key=lambda x: x.recommendation_score, reverse=True)
        elif strategy == 'aggressive':
            # 激进型：优先推荐高质量专业（分数线高）
            predictions.sort(key=lambda x: x.score_line, reverse=True)
        else:
            # 默认按通过率排序
            predictions.sort(key=lambda x: x.pass_probability, reverse=True)
        
        # 取前 N 个
        top_predictions = predictions[:top_n]
        
        # 标记推荐理由
        for i, pred in enumerate(top_predictions, 1):
            pred.is_recommended = True
            if pred.pass_probability >= 0.8:
                pred.recommendation_reason = f"高通过率 ({pred.pass_probability:.1%})，第 {i} 推荐"
            elif pred.pass_probability >= 0.6:
                pred.recommendation_reason = f"中等通过率 ({pred.pass_probability:.1%})，第 {i} 推荐"
            else:
                pred.recommendation_reason = f"冲刺选择，第 {i} 推荐"
        
        return top_predictions
    
    def predict_batch(self, student_scores: List[float], 
                     school: str, major: str = None) -> List[PredictionResult]:
        """
        批量预测
        
        Args:
            student_scores: 学生分数列表
            school: 学校名称
            major: 专业名称
        
        Returns:
            预测结果列表
        """
        results = []
        for score in student_scores:
            result = self.predict_probability(score, school, major)
            results.append(result)
        return results
    
    def print_prediction(self, result: PredictionResult):
        """打印预测结果"""
        print(f"\n{'='*60}")
        print(f"复试通过概率预测结果")
        print(f"{'='*60}")
        print(f"学校:     {result.school}")
        print(f"专业:     {result.major}")
        print(f"考生分数: {result.student_score}")
        print(f"分数线:   {result.score_line}")
        print(f"分差:     {result.student_score - result.score_line:+.0f}")
        print(f"通过概率: {result.pass_probability:.1%}")
        
        if result.pass_probability >= 0.8:
            print(f"评级:     优秀 ✓")
        elif result.pass_probability >= 0.6:
            print(f"评级:     良好")
        elif result.pass_probability >= 0.5:
            print(f"评级:     中等")
        else:
            print(f"评级:     较低 ✗")
        print(f"{'='*60}")
    
    def print_recommendations(self, recommendations: List[PredictionResult]):
        """打印推荐结果"""
        print(f"\n{'='*80}")
        print(f"智能推荐结果（基于考生分数 {recommendations[0].student_score}）")
        print(f"{'='*80}")
        print(f"{'序号':<6} {'学校':<15} {'专业':<20} {'分数线':<8} {'通过概率':<10} {'推荐理由'}")
        print(f"{'-'*80}")
        
        for i, rec in enumerate(recommendations, 1):
            print(f"{i:<6} {rec.school:<15} {rec.major:<20} "
                 f"{rec.score_line:<8} {rec.pass_probability:<10.1%} {rec.recommendation_reason}")
        
        print(f"{'='*80}")


# 修复导入问题
import os


if __name__ == '__main__':
    # 测试预测器（需要先训练模型）
    print("=" * 60)
    print("测试预测器")
    print("=" * 60)
    print("\n注意：请先运行 main.py 训练模型，然后再测试预测器\n")
    
    # 示例代码（需要训练好的模型）
    try:
        # 创建预测器
        predictor = AdmissionPredictor()
        
        # 测试单个预测
        print("\n" + "=" * 60)
        print("测试 1：单个预测")
        print("=" * 60)
        result = predictor.predict_probability(
            student_score=320,
            school='宁夏大学',
            major='计算机科学与技术'
        )
        predictor.print_prediction(result)
        
        # 测试推荐
        print("\n" + "=" * 60)
        print("测试 2：智能推荐")
        print("=" * 60)
        recommendations = predictor.recommend_majors(
            student_score=315,
            school=None,  # 推荐所有学校
            top_n=5,
            strategy='balanced'
        )
        predictor.print_recommendations(recommendations)
        
        # 测试批量预测
        print("\n" + "=" * 60)
        print("测试 3：批量预测")
        print("=" * 60)
        scores = [300, 310, 320, 330, 340]
        batch_results = predictor.predict_batch(
            student_scores=scores,
            school='宁夏大学',
            major='计算机科学与技术'
        )
        for res in batch_results:
            print(f"分数 {res.student_score}: 通过率 {res.pass_probability:.1%}")
        
    except Exception as e:
        print(f"错误: {e}")
        print("请先运行训练脚本训练模型")
