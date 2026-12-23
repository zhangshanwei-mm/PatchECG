"""Linear projection used in the encoder comparison."""
import torch
from torch import nn


class Projection1(nn.Module):
    def __init__(self, 
                 input_dim: int, 
                 output_dim: int, 
                 activation: str = None,
                 bias: bool = True,
                 layer_norm: bool = False,
                 dropout: float = 0.0):
        """
        投影模型 (Model1)
        
        参数:
        input_dim: 输入特征维度
        output_dim: 输出特征维度
        activation: 激活函数类型 [None, 'relu', 'gelu', 'sigmoid', 'tanh']
        bias: 是否使用偏置项
        layer_norm: 是否使用Layer Normalization
        dropout: Dropout概率 (0.0表示不使用)
        """
        super(Projection1, self).__init__()
        
        # 核心投影层
        self.projection = nn.Linear(input_dim, output_dim, bias=bias)
        
        # 激活函数
        self.activation = None
        if activation:
            activation = activation.lower()
            if activation == 'relu':
                self.activation = nn.ReLU()
            elif activation == 'gelu':
                self.activation = nn.GELU()
            elif activation == 'sigmoid':
                self.activation = nn.Sigmoid()
            elif activation == 'tanh':
                self.activation = nn.Tanh()
            else:
                raise ValueError(f"不支持的激活函数: {activation}")
        
        # Layer Normalization
        self.layer_norm = nn.LayerNorm(output_dim) if layer_norm else None
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 应用投影
        x = self.projection(x)
        
        # 应用激活函数 (如果有)
        if self.activation:
            x = self.activation(x)
        
        # 应用Layer Normalization (如果有)
        if self.layer_norm:
            x = self.layer_norm(x)
        
        # 应用Dropout (如果有)
        if self.dropout:
            x = self.dropout(x)
            
        return x

    def __repr__(self):
        """模型描述"""
        params = f"input_dim={self.projection.in_features}, output_dim={self.projection.out_features}"
        if self.activation:
            params += f", activation={self.activation.__class__.__name__}"
        if self.layer_norm:
            params += f", layer_norm=True"
        if self.dropout:
            params += f", dropout={self.dropout.p}"
        return f"Model1({params})"
