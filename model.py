"""
PyTorch 神经网络模型
定义用于研究生录取预测的深度学习模型
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdmissionPredictor(nn.Module):
    """
    研究生录取预测模型
    
    网络结构：
    输入层 (12维) -> 隐藏层1 (64维) -> 隐藏层2 (32维) -> 隐藏层3 (16维) -> 输出层 (1维)
    
    特点：
    - 使用 ReLU 激活函数
    - 包含 BatchNorm 层加速训练
    - 使用 Dropout 防止过拟合
    - 输出层使用 Sigmoid 将预测值映射到 [0, 1] 概率区间
    """
    
    def __init__(self, input_dim: int = 12, hidden_dims: list = None, 
                 dropout_rate: float = 0.3):
        """
        初始化模型
        
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            dropout_rate: Dropout 概率
        """
        super(AdmissionPredictor, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [64, 32, 16]
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # 构建网络层
        layers = []
        prev_dim = input_dim
        
        # 隐藏层
        for idx, hidden_dim in enumerate(hidden_dims):
            # 线性层
            layers.append(nn.Linear(prev_dim, hidden_dim))
            # BatchNorm
            layers.append(nn.BatchNorm1d(hidden_dim))
            # ReLU 激活
            layers.append(nn.ReLU())
            # Dropout
            layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        # 输出层（不含 Dropout 和 BatchNorm）
        layers.append(nn.Linear(prev_dim, 1))
        
        # 组合所有层
        self.network = nn.Sequential(*layers)
        
        # 输出层的 Sigmoid 激活
        self.sigmoid = nn.Sigmoid()
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Xavier 初始化
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 (batch_size, input_dim)
        
        Returns:
            预测概率 (batch_size, 1)
        """
        # 通过网络层
        x = self.network(x)
        
        # 应用 Sigmoid 获得概率
        x = self.sigmoid(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测（推理模式）
        
        Args:
            x: 输入特征
        
        Returns:
            预测概率
        """
        self.eval()
        with torch.no_grad():
            predictions = self.forward(x)
        return predictions
    
    def get_num_params(self) -> int:
        """获取模型参数总数"""
        return sum(p.numel() for p in self.parameters())
    
    def get_num_trainable_params(self) -> int:
        """获取可训练参数总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class AdmissionPredictorV2(nn.Module):
    """
    研究生录取预测模型 V2（改进版）
    
    改进点：
    - 使用残差连接
    - 使用 LeakyReLU 激活函数
    - 添加注意力机制
    """
    
    def __init__(self, input_dim: int = 12, hidden_dims: list = None, 
                 dropout_rate: float = 0.3):
        super(AdmissionPredictorV2, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # 输入层
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout_rate)
        )
        
        # 隐藏层（带残差连接）
        self.hidden_layers = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            self.hidden_layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dims[i], hidden_dims[i + 1]),
                    nn.BatchNorm1d(hidden_dims[i + 1]),
                    nn.LeakyReLU(0.1),
                    nn.Dropout(dropout_rate)
                )
            )
        
        # 输出层
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[0] // 4),
            nn.ReLU(),
            nn.Linear(hidden_dims[0] // 4, hidden_dims[0]),
            nn.Sigmoid()
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 输入层
        x = self.input_layer(x)
        
        # 应用注意力
        attention_weights = self.attention(x)
        x = x * attention_weights
        
        # 隐藏层
        for hidden_layer in self.hidden_layers:
            residual = x
            x = hidden_layer(x)
            # 残差连接（如果维度匹配）
            if residual.shape == x.shape:
                x = x + residual
        
        # 输出层
        x = self.output_layer(x)
        x = torch.sigmoid(x)
        
        return x


class ResidualBlock(nn.Module):
    """残差块"""
    
    def __init__(self, in_dim: int, out_dim: int, dropout_rate: float = 0.3):
        super(ResidualBlock, self).__init__()
        
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.bn1 = nn.BatchNorm1d(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout_rate)
        
        # 如果维度不同，使用线性层调整
        self.shortcut = nn.Sequential()
        if in_dim != out_dim:
            self.shortcut = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.fc2(out)
        out = self.bn2(out)
        
        out += residual
        out = F.relu(out)
        
        return out


class AdmissionPredictorResNet(nn.Module):
    """
    基于 ResNet 架构的录取预测模型
    """
    
    def __init__(self, input_dim: int = 12, hidden_dim: int = 64, 
                 num_blocks: int = 3, dropout_rate: float = 0.3):
        super(AdmissionPredictorResNet, self).__init__()
        
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, hidden_dim, dropout_rate)
            for _ in range(num_blocks)
        ])
        
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.output_layer(x)
        
        return x


if __name__ == '__main__':
    # 测试模型
    print("=" * 60)
    print("测试模型")
    print("=" * 60)
    
    # 创建模型
    model = AdmissionPredictor(
        input_dim=12,
        hidden_dims=[64, 32, 16],
        dropout_rate=0.3
    )
    
    print(f"\n模型架构:")
    print(model)
    
    print(f"\n模型参数总数: {model.get_num_params()}")
    print(f"可训练参数: {model.get_num_trainable_params()}")
    
    # 测试前向传播
    batch_size = 32
    input_dim = 12
    x = torch.randn(batch_size, input_dim)
    
    print(f"\n输入形状: {x.shape}")
    
    # 前向传播
    output = model(x)
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
    
    # 测试 V2 模型
    print("\n" + "=" * 60)
    print("测试 V2 模型")
    print("=" * 60)
    
    model_v2 = AdmissionPredictorV2(input_dim=12, hidden_dims=[128, 64, 32])
    output_v2 = model_v2(x)
    
    print(f"V2 模型参数总数: {model_v2.get_num_params()}")
    print(f"V2 输出形状: {output_v2.shape}")
    print(f"V2 输出范围: [{output_v2.min():.4f}, {output_v2.max():.4f}]")
    
    # 测试 ResNet 模型
    print("\n" + "=" * 60)
    print("测试 ResNet 模型")
    print("=" * 60)
    
    model_resnet = AdmissionPredictorResNet(input_dim=12, hidden_dim=64, num_blocks=3)
    output_resnet = model_resnet(x)
    
    print(f"ResNet 模型参数总数: {model_resnet.get_num_params()}")
    print(f"ResNet 输出形状: {output_resnet.shape}")
    print(f"ResNet 输出范围: [{output_resnet.min():.4f}, {output_resnet.max():.4f}]")
