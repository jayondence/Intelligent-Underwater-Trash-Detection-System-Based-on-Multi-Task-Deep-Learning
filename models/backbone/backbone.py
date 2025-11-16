"""加强的Backbone模块 - 保持接口兼容"""

import torch.nn as nn

class Backbone(nn.Module):
    """加强的Backbone - 增加深度但保持接口不变"""
    
    def __init__(self, in_channels=3, features=16):
        super().__init__()
        
        # 🎯 保持接口兼容，但增加网络深度
        self.features = nn.Sequential(
            # 阶段1: 下采样
            nn.Conv2d(in_channels, features, 3, padding=1, stride=2),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            
            # 阶段2: 特征提取
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.BatchNorm2d(features*2),
            nn.ReLU(inplace=True),
            
            # 阶段3: 下采样
            nn.Conv2d(features*2, features*4, 3, padding=1, stride=2),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True),
            
            # 阶段4: 深层特征
            nn.Conv2d(features*4, features*4, 3, padding=1),
            nn.BatchNorm2d(features*4),
            nn.ReLU(inplace=True),
            
            # 阶段5: 输出特征增强
            nn.Conv2d(features*4, features*8, 3, padding=1),
            nn.BatchNorm2d(features*8),
            nn.ReLU(inplace=True),
        )
        
        # 🎯 输出通道数
        self.out_channels = features * 8

    def forward(self, x):
        # 🎯 接口完全兼容
        return self.features(x)

# 🎯 保持原有类名兼容
__all__ = ["TinyBackbone"]