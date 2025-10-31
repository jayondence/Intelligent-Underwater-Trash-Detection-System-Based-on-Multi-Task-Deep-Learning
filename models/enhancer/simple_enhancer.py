"""改进的增强器模块"""

import torch
import torch.nn as nn

class ImprovedEnhancer(nn.Module):
    """改进的增强解码器：残差连接 + 更深的网络"""
    
    def __init__(self, in_channels=3, features=32,**kwargs):
        super().__init__()
        
        # 编码部分 - 提取特征
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 处理部分 - 特征变换
        self.process = nn.Sequential(
            nn.Conv2d(features*2, features*2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features*2, features*2, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 解码部分 - 恢复图像
        self.decoder = nn.Sequential(
            nn.Conv2d(features*2, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, in_channels, 3, padding=1),
        )
        
        # 残差连接
        self.residual = nn.Conv2d(in_channels, in_channels, 1)
        
    def forward(self, x):
        identity = self.residual(x)  # 残差连接
        x = self.encoder(x)
        x = self.process(x)
        x = self.decoder(x)
        # 残差连接 + sigmoid激活确保输出在[0,1]范围
        return torch.sigmoid(x + identity)

# 保持向后兼容
SimpleEnhancer = ImprovedEnhancer

__all__ = ["ImprovedEnhancer", "SimpleEnhancer"]