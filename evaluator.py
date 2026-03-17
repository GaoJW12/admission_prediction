"""
模型评估和可视化模块
负责模型评估、指标计算、结果可视化
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, 
    roc_curve, precision_recall_curve
)
import os
from typing import Dict, Tuple, List
import json

from config import Config
from model import AdmissionPredictor


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model, device: str = None, config: Config = None):
        """
        初始化评估器
        
        Args:
            model: 训练好的模型
            device: 设备
            config: 配置
        """
        self.model = model
        self.device = device if device else Config.DEVICE
        self.config = config if config else Config
        
        # 创建图表目录
        os.makedirs(self.config.CHARTS_DIR, exist_ok=True)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        sns.set_style(self.config.CHART_STYLE)
    
    def evaluate(self, test_loader) -> Dict:
        """
        在测试集上评估模型
        
        Args:
            test_loader: 测试数据加载器
        
        Returns:
            评估指标字典
        """
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)
                
                # 预测
                outputs = self.model(features)
                probabilities = outputs.cpu().numpy()
                predictions = (probabilities > self.config.PROBABILITY_THRESHOLD).astype(int)
                
                all_predictions.extend(predictions.flatten())
                all_labels.extend(labels.cpu().numpy().flatten())
                all_probabilities.extend(probabilities.flatten())
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        # 计算指标
        metrics = {
            'accuracy': accuracy_score(all_labels, all_predictions),
            'precision': precision_score(all_labels, all_predictions, zero_division=0),
            'recall': recall_score(all_labels, all_predictions, zero_division=0),
            'f1': f1_score(all_labels, all_predictions, zero_division=0),
            'auc': roc_auc_score(all_labels, all_probabilities)
        }
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_predictions)
        
        print(f"\n{'='*60}")
        print(f"模型评估结果")
        print(f"{'='*60}")
        print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
        print(f"精确率 (Precision): {metrics['precision']:.4f}")
        print(f"召回率 (Recall):    {metrics['recall']:.4f}")
        print(f"F1 分数:           {metrics['f1']:.4f}")
        print(f"AUC:               {metrics['auc']:.4f}")
        print(f"{'='*60}")
        
        # 保存评估结果
        self._save_metrics(metrics)
        
        # 生成可视化
        self._plot_confusion_matrix(cm)
        self._plot_roc_curve(all_labels, all_probabilities)
        self._plot_precision_recall_curve(all_labels, all_probabilities)
        self._plot_prediction_distribution(all_labels, all_probabilities)
        
        return metrics
    
    def _save_metrics(self, metrics: Dict):
        """保存评估指标到 JSON"""
        metrics_path = os.path.join(self.config.LOGS_DIR, 'evaluation_metrics.json')
        
        metrics_serializable = {k: float(v) for k, v in metrics.items()}
        
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_serializable, f, indent=2, ensure_ascii=False)
        
        print(f'✓ 评估指标已保存: {metrics_path}')
    
    def _plot_confusion_matrix(self, cm: np.ndarray):
        """绘制混淆矩阵"""
        plt.figure(figsize=self.config.FIGURE_SIZE)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['未通过', '通过'],
                   yticklabels=['未通过', '通过'])
        
        plt.title('混淆矩阵', fontsize=14, fontweight='bold')
        plt.xlabel('预测标签', fontsize=12)
        plt.ylabel('真实标签', fontsize=12)
        plt.tight_layout()
        
        path = os.path.join(self.config.CHARTS_DIR, 'confusion_matrix.png')
        plt.savefig(path, dpi=self.config.DPI, bbox_inches='tight')
        plt.close()
        
        print(f'✓ 混淆矩阵已保存: {path}')
    
    def _plot_roc_curve(self, y_true: np.ndarray, y_prob: np.ndarray):
        """绘制 ROC 曲线"""
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        
        plt.figure(figsize=self.config.FIGURE_SIZE)
        
        plt.plot(fpr, tpr, color=self.config.COLORS['test'], 
                label=f'ROC 曲线 (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', label='随机分类器')
        
        plt.xlabel('假正率 (False Positive Rate)', fontsize=12)
        plt.ylabel('真正率 (True Positive Rate)', fontsize=12)
        plt.title('ROC 曲线', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        path = os.path.join(self.config.CHARTS_DIR, 'roc_curve.png')
        plt.savefig(path, dpi=self.config.DPI, bbox_inches='tight')
        plt.close()
        
        print(f'✓ ROC 曲线已保存: {path}')
    
    def _plot_precision_recall_curve(self, y_true: np.ndarray, y_prob: np.ndarray):
        """绘制精确率-召回率曲线"""
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        
        plt.figure(figsize=self.config.FIGURE_SIZE)
        
        plt.plot(recall, precision, color=self.config.COLORS['test'],
                label='精确率-召回率曲线')
        
        # 标记最佳阈值
        best_idx = np.argmax(f1_scores)
        plt.plot(recall[best_idx], precision[best_idx], 'ro',
                label=f'最佳阈值 (threshold={thresholds[best_idx]:.3f})')
        
        plt.xlabel('召回率 (Recall)', fontsize=12)
        plt.ylabel('精确率 (Precision)', fontsize=12)
        plt.title('精确率-召回率曲线', fontsize=14, fontweight='bold')
        plt.legend(loc='lower left', fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        path = os.path.join(self.config.CHARTS_DIR, 'precision_recall_curve.png')
        plt.savefig(path, dpi=self.config.DPI, bbox_inches='tight')
        plt.close()
        
        print(f'✓ 精确率-召回率曲线已保存: {path}')
    
    def _plot_prediction_distribution(self, y_true: np.ndarray, y_prob: np.ndarray):
        """绘制预测概率分布"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 通过 vs 未通过的概率分布
        pass_probs = y_prob[y_true == 1]
        fail_probs = y_prob[y_true == 0]
        
        axes[0].hist(pass_probs, bins=30, alpha=0.7, label='通过', 
                    color=self.config.COLORS['pass'])
        axes[0].hist(fail_probs, bins=30, alpha=0.7, label='未通过',
                    color=self.config.COLORS['fail'])
        axes[0].axvline(self.config.PROBABILITY_THRESHOLD, 
                      color='red', linestyle='--', 
                      label=f'阈值 ({self.config.PROBABILITY_THRESHOLD})')
        axes[0].set_xlabel('预测概率', fontsize=12)
        axes[0].set_ylabel('样本数', fontsize=12)
        axes[0].set_title('预测概率分布', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # 通过 vs 未通过的统计
        pass_mean = pass_probs.mean()
        fail_mean = fail_probs.mean()
        pass_std = pass_probs.std()
        fail_std = fail_probs.std()
        
        categories = ['通过', '未通过']
        means = [pass_mean, fail_mean]
        stds = [pass_std, fail_std]
        
        axes[1].bar(categories, means, yerr=stds, capsize=5,
                   color=[self.config.COLORS['pass'], self.config.COLORS['fail']],
                   alpha=0.7)
        axes[1].axhline(self.config.PROBABILITY_THRESHOLD, 
                      color='red', linestyle='--',
                      label=f'阈值 ({self.config.PROBABILITY_THRESHOLD})')
        axes[1].set_ylabel('预测概率', fontsize=12)
        axes[1].set_title('预测概率统计', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        path = os.path.join(self.config.CHARTS_DIR, 'prediction_distribution.png')
        plt.savefig(path, dpi=self.config.DPI, bbox_inches='tight')
        plt.close()
        
        print(f'✓ 预测分布图已保存: {path}')


class TrainingVisualizer:
    """训练过程可视化"""
    
    def __init__(self, config: Config = None):
        """
        初始化可视化器
        
        Args:
            config: 配置
        """
        self.config = config if config else Config
        
        # 创建图表目录
        os.makedirs(self.config.CHARTS_DIR, exist_ok=True)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        sns.set_style(self.config.CHART_STYLE)
    
    def plot_training_history(self, history: Dict):
        """
        绘制训练历史
        
        Args:
            history: 训练历史字典
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # 损失曲线
        axes[0, 0].plot(epochs, history['train_loss'], 
                       color=self.config.COLORS['train'],
                       label='训练集', linewidth=2)
        axes[0, 0].plot(epochs, history['val_loss'],
                       color=self.config.COLORS['val'],
                       label='验证集', linewidth=2)
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('损失', fontsize=12)
        axes[0, 0].set_title('训练损失', fontsize=14, fontweight='bold')
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # 准确率曲线
        axes[0, 1].plot(epochs, history['train_acc'],
                       color=self.config.COLORS['train'],
                       label='训练集', linewidth=2)
        axes[0, 1].plot(epochs, history['val_acc'],
                       color=self.config.COLORS['val'],
                       label='验证集', linewidth=2)
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('准确率', fontsize=12)
        axes[0, 1].set_title('训练准确率', fontsize=14, fontweight='bold')
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)
        
        # 学习率曲线
        axes[1, 0].plot(epochs, history['learning_rate'],
                       color=self.config.COLORS['test'],
                       linewidth=2)
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('学习率', fontsize=12)
        axes[1, 0].set_title('学习率变化', fontsize=14, fontweight='bold')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 损失和准确率对比
        ax_loss = axes[1, 1]
        ax_acc = ax_loss.twinx()
        
        ax_loss.plot(epochs, history['train_loss'],
                    color=self.config.COLORS['train'],
                    label='训练损失', linewidth=2, alpha=0.7)
        ax_loss.plot(epochs, history['val_loss'],
                    color=self.config.COLORS['val'],
                    label='验证损失', linewidth=2, alpha=0.7)
        
        ax_acc.plot(epochs, history['train_acc'],
                   color='darkgreen',
                   label='训练准确率', linewidth=2, linestyle='--', alpha=0.7)
        ax_acc.plot(epochs, history['val_acc'],
                   color='darkorange',
                   label='验证准确率', linewidth=2, linestyle='--', alpha=0.7)
        
        ax_loss.set_xlabel('Epoch', fontsize=12)
        ax_loss.set_ylabel('损失', fontsize=12)
        ax_acc.set_ylabel('准确率', fontsize=12)
        
        # 合并图例
        lines1, labels1 = ax_loss.get_legend_handles_labels()
        lines2, labels2 = ax_acc.get_legend_handles_labels()
        ax_loss.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=8)
        
        axes[1, 1].set_title('损失与准确率对比', fontsize=14, fontweight='bold')
        ax_loss.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        path = os.path.join(self.config.CHARTS_DIR, 'training_history.png')
        plt.savefig(path, dpi=self.config.DPI, bbox_inches='tight')
        plt.close()
        
        print(f'✓ 训练历史图已保存: {path}')


if __name__ == '__main__':
    # 测试评估器
    print("测试评估器...")
    print("请先运行训练器生成模型，再运行评估器。")
