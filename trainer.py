"""
训练器模块
负责模型训练、验证、早停、模型保存等功能
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import json
from typing import Dict, Tuple, Optional
import time
from datetime import datetime

from config import Config
from model import AdmissionPredictor


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience: int = 20, min_delta: float = 0.001, 
                 verbose: bool = True):
        """
        初始化早停
        
        Args:
            patience: 容忍的 epoch 数
            min_delta: 最小改善阈值
            verbose: 是否打印信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_loss = float('inf')
    
    def __call__(self, val_loss: float) -> bool:
        """
        判断是否早停
        
        Args:
            val_loss: 验证集损失
        
        Returns:
            是否停止训练
        """
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.best_loss = val_loss
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'  早停计数: {self.counter}/{self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


class Trainer:
    """模型训练器"""
    
    def __init__(self, model: nn.Module, train_loader, val_loader, test_loader,
                 device: str = None, config: Config = None):
        """
        初始化训练器
        
        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            device: 设备
            config: 配置
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        if device is None:
            self.device = Config.DEVICE
        else:
            self.device = device
        
        if config is None:
            self.config = Config
        else:
            self.config = config
        
        # 将模型移到设备
        self.model = self.model.to(self.device)
        
        # 定义损失函数
        self.criterion = nn.BCELoss()
        
        # 定义优化器
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=self.config.SCHEDULER_FACTOR,
            patience=self.config.SCHEDULER_PATIENCE,
            verbose=True
        )
        
        # 早停
        self.early_stopping = EarlyStopping(
            patience=self.config.EARLY_STOPPING_PATIENCE,
            min_delta=self.config.EARLY_STOPPING_MIN_DELTA,
            verbose=True
        )
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        # 创建输出目录
        os.makedirs(self.config.MODELS_DIR, exist_ok=True)
        os.makedirs(self.config.CHECKPOINTS_DIR, exist_ok=True)
        os.makedirs(self.config.LOGS_DIR, exist_ok=True)
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        训练一个 epoch
        
        Returns:
            (平均损失, 准确率)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (features, labels) in enumerate(self.train_loader):
            # 移到设备
            features = features.to(self.device)
            labels = labels.to(self.device).unsqueeze(1)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(features)
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            predicted = (outputs > self.config.PROBABILITY_THRESHOLD).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
        
        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def validate(self, loader) -> Tuple[float, float]:
        """
        验证/测试
        
        Args:
            loader: 数据加载器
        
        Returns:
            (平均损失, 准确率)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for features, labels in loader:
                # 移到设备
                features = features.to(self.device)
                labels = labels.to(self.device).unsqueeze(1)
                
                # 前向传播
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                
                # 统计
                total_loss += loss.item()
                predicted = (outputs > self.config.PROBABILITY_THRESHOLD).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / len(loader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def train(self, num_epochs: int = None) -> Dict:
        """
        训练模型
        
        Args:
            num_epochs: 训练轮数
        
        Returns:
            训练历史
        """
        if num_epochs is None:
            num_epochs = self.config.NUM_EPOCHS
        
        print(f"\n{'='*60}")
        print(f"开始训练模型")
        print(f"{'='*60}")
        print(f"设备: {self.device}")
        print(f"训练轮数: {num_epochs}")
        print(f"批次大小: {self.config.BATCH_SIZE}")
        print(f"学习率: {self.config.LEARNING_RATE}")
        print(f"早停 patience: {self.config.EARLY_STOPPING_PATIENCE}")
        print(f"{'='*60}\n")
        
        best_val_loss = float('inf')
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate(self.val_loader)
            
            # 学习率调度
            self.scheduler.step(val_loss)
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(
                self.optimizer.param_groups[0]['lr']
            )
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model(self.config.BEST_MODEL_PATH, is_best=True)
                print(f'  ✓ 保存最佳模型 (val_loss: {val_loss:.4f})')
            
            # 打印进度
            epoch_time = time.time() - epoch_start_time
            print(f'Epoch [{epoch+1}/{num_epochs}] ({epoch_time:.1f}s)')
            print(f'  训练集 - 损失: {train_loss:.4f}, 准确率: {train_acc:.4f}')
            print(f'  验证集 - 损失: {val_loss:.4f}, 准确率: {val_acc:.4f}')
            print(f'  学习率: {self.optimizer.param_groups[0]["lr"]:.6f}')
            
            # 早停检查
            if self.early_stopping(val_loss):
                print(f'\n早停触发，停止训练！')
                print(f'最佳验证损失: {self.early_stopping.best_loss:.4f}')
                break
        
        total_time = time.time() - start_time
        print(f'\n训练完成！总耗时: {total_time:.1f}s ({total_time/60:.1f}min)')
        
        # 保存训练历史
        self.save_history()
        
        # 在测试集上评估
        print(f'\n在测试集上评估...')
        test_loss, test_acc = self.validate(self.test_loader)
        print(f'测试集 - 损失: {test_loss:.4f}, 准确率: {test_acc:.4f}')
        
        return self.history
    
    def save_model(self, path: str, is_best: bool = False):
        """
        保存模型
        
        Args:
            path: 保存路径
            is_best: 是否是最佳模型
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'input_dim': self.config.INPUT_DIM,
                'hidden_dims': self.config.HIDDEN_DIMS,
                'dropout_rate': self.config.DROPOUT_RATE
            },
            'history': self.history
        }
        
        if is_best:
            checkpoint['best_loss'] = self.early_stopping.best_loss
        
        torch.save(checkpoint, path)
        
        # 如果是最佳模型，同时保存为最终模型
        if is_best:
            torch.save(checkpoint, self.config.MODEL_PATH)
    
    def load_model(self, path: str, model: nn.Module = None):
        """
        加载模型
        
        Args:
            path: 模型路径
            model: 模型实例（如果为 None，使用 self.model）
        """
        if model is None:
            model = self.model
        
        checkpoint = torch.load(path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        print(f'✓ 模型加载成功: {path}')
        return model
    
    def save_history(self):
        """保存训练历史到 JSON"""
        history_path = os.path.join(self.config.LOGS_DIR, 'training_history.json')
        
        # 转换 numpy 类型为 Python 类型
        history_serializable = {}
        for key, values in self.history.items():
            history_serializable[key] = [float(v) for v in values]
        
        with open(history_path, 'w', encoding='utf-8') as f:
            json.dump(history_serializable, f, indent=2, ensure_ascii=False)
        
        print(f'✓ 训练历史已保存: {history_path}')
    
    def get_model_summary(self) -> Dict:
        """获取模型摘要信息"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() 
                               if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 * 1024),  # 假设 float32
            'device': str(self.device),
            'training_samples': len(self.train_loader.dataset),
            'validation_samples': len(self.val_loader.dataset),
            'test_samples': len(self.test_loader.dataset)
        }


if __name__ == '__main__':
    # 测试训练器
    from data_processor import DataProcessor
    
    # 加载数据
    processor = DataProcessor()
    df = processor.load_data()
    processed_df = processor.engineer_features(df)
    train_dataset, val_dataset, test_dataset = processor.split_data()
    train_loader, val_loader, test_loader = processor.create_data_loaders(
        train_dataset, val_dataset, test_dataset
    )
    
    # 创建模型
    model = AdmissionPredictor(
        input_dim=Config.INPUT_DIM,
        hidden_dims=Config.HIDDEN_DIMS,
        dropout_rate=Config.DROPOUT_RATE
    )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=Config.DEVICE
    )
    
    # 显示模型摘要
    summary = trainer.get_model_summary()
    print("\n模型摘要:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    # 训练模型（测试用，只训练几个 epoch）
    print("\n测试训练...")
    history = trainer.train(num_epochs=5)
