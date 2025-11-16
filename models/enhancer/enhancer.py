"""改进的增强器模块 - 保持接口兼容"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ImprovedEnhancer(nn.Module):
    """改进的增强解码器：基于共享特征 + 残差连接"""
    
    def __init__(self, in_channels=3, features=32, **kwargs):
        super().__init__()
        
        # 🎯 保持接口兼容：仍然接受in_channels参数
        # 但实际使用时应该传入共享特征通道数
        
        # 特征处理模块 - 处理共享特征
        self.feature_processor = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features*2, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 上采样路径 - 恢复到原始图像尺寸
        self.upsample_path = nn.Sequential(
            nn.Conv2d(features*2, features, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(features, features//2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(features//2, 3, 3, padding=1),  # 输出RGB图像
        )
        
        # 残差连接 - 与原始图像融合
        self.residual_scale = nn.Parameter(torch.tensor(0.1))  # 可学习的融合权重
        
    def forward(self, shared_features, original_img=None):
        """
        前向传播 - 保持接口兼容
        参数:
            shared_features: 共享特征 [B, C, H, W]
            original_img: 原始图像 [B, 3, H_orig, W_orig] (可选，用于残差连接)
        """
        # 处理共享特征
        x = self.feature_processor(shared_features)
        
        # 上采样到接近原始尺寸
        enhanced = self.upsample_path(x)
        
        # 如果提供了原始图像，进行尺寸对齐和残差连接
        if original_img is not None:
            # 确保enhanced与original_img尺寸一致
            if enhanced.shape[2:] != original_img.shape[2:]:
                enhanced = F.interpolate(enhanced, size=original_img.shape[2:], 
                                       mode='bilinear', align_corners=False)
            
            # 残差连接：enhanced = enhanced + α * original_img
            enhanced = enhanced + self.residual_scale * original_img
        
        # 使用sigmoid确保输出在[0,1]范围
        return torch.sigmoid(enhanced)

# 🎯 保持向后兼容 - 但建议新代码使用ImprovedEnhancer
class SimpleEnhancer(nn.Module):
    """兼容版本：包装ImprovedEnhancer以保持原有接口"""
    
    def __init__(self, in_channels=3, features=32, **kwargs):
        super().__init__()
        # 注意：这里的in_channels应该是共享特征的通道数，不是图像通道数
        self.enhancer = ImprovedEnhancer(in_channels, features, **kwargs)
    
    def forward(self, x):
        # 🎯 兼容原有接口：只接受一个输入
        # 假设x是共享特征，没有原始图像用于残差连接
        return self.enhancer(x, original_img=None)

__all__ = ["ImprovedEnhancer", "SimpleEnhancer"]