# models/enhancer/enhancer.py
"""
改进的增强器模块 - 轻量U-Net + PixelShuffle + 跳跃连接
修复：移除对neck特征的依赖，专注于图像重建任务
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNReLU(nn.Module):
    """标准卷积块"""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = (k - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """轻量残差块"""
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvBNReLU(ch, ch, k=3, s=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.conv1(x)
        y = self.conv2(y)
        return self.act(x + y)


class PSUpsample(nn.Module):
    """
    [新版] 上采样模块：双线性插值 + 卷积
    作用：彻底消除棋盘格网格伪影
    """
    def __init__(self, in_ch, out_ch, scale=2):
        super().__init__()
        self.scale = scale
        # 这里的卷积不再负责变大，只负责精修特征
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # 1. 先用数学方法拉大 (Bilinear Interpolation)
        # align_corners=False 是消除伪影的关键参数
        x = F.interpolate(x, scale_factor=self.scale, mode='bilinear', align_corners=False)
        
        # 2. 再用卷积层提取特征
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class ImprovedEnhancer(nn.Module):
    """
    轻量U-Net风格增强头 - 修复版本
    输入：融合后的编码器特征（来自FeatureFusionAdapter）
    设计：专注于图像重建，不依赖检测优化特征
    """
    
    def __init__(
        self,
        in_channels=256,          # 输入：融合后的特征通道
        base_channels=32,         # 解码器基础通道
        num_upsamples=3,          # 上采样次数（从H/4恢复到H）
        use_residual=True,        # 是否使用残差连接
        **kwargs
    ):
        super().__init__()
        assert num_upsamples in (2, 3), "上采样次数应为2或3"
        
        self.num_upsamples = num_upsamples
        self.use_residual = use_residual

        # 1) 输入投影
        self.proj = ConvBNReLU(in_channels, base_channels * 4, k=1, s=1)

        # 2) 上采样块序列
        # up1: 从H/4到H/2
        self.up1 = PSUpsample(base_channels * 4, base_channels * 2, scale=2)
        self.res1 = ResBlock(base_channels * 2)

        # up2: 从H/2到H
        self.up2 = PSUpsample(base_channels * 2, base_channels, scale=2)
        self.res2 = ResBlock(base_channels)

        # up3: 可选，从H到H（保持尺寸）
        if self.num_upsamples == 3:
            self.up3 = PSUpsample(base_channels, base_channels // 2, scale=2)
            self.res3 = ResBlock(base_channels // 2)
            final_in_ch = base_channels // 2
        else:
            final_in_ch = base_channels

        # 3) 输出头
        self.out_conv = nn.Conv2d(final_in_ch, 3, kernel_size=3, stride=1, padding=1)

        # 可学习残差权重
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, fused_features, original_img=None):
        """
        参数:
          fused_features: 融合后的编码器特征 [B, C, H/4, W/4]
          original_img: 原始图像 [B, 3, H, W]，用于残差融合
          
        返回:
          enhanced: 增强后的图像 [B, 3, H, W]，数值范围[0,1]
        """
        # 特征处理
        x = self.proj(fused_features)  # [B, 4B, H/4, W/4]
        
        # 上采样路径
        x = self.up1(x)  # [B, 2B, H/2, W/2]
        x = self.res1(x)
        
        x = self.up2(x)  # [B, B, H, W]  
        x = self.res2(x)
        
        if self.num_upsamples == 3:
            x = self.up3(x)  # [B, B//2, H, W]
            x = self.res3(x)

        # 生成增强图像
        enhanced = self.out_conv(x)  # [B, 3, H, W]
        
        # 残差融合（可选）
        if original_img is not None and self.use_residual:
            # 确保尺寸匹配
            if enhanced.shape[2:] != original_img.shape[2:]:
                enhanced = F.interpolate(enhanced, size=original_img.shape[2:], 
                                       mode='bilinear', align_corners=False)
            enhanced = enhanced + self.residual_scale * original_img

        return torch.sigmoid(enhanced)


# 兼容性封装
class SimpleEnhancer(nn.Module):
    """简化接口版本"""
    def __init__(self, in_channels=256, features=32, num_upsamples=3, **kwargs):
        super().__init__()
        self.enhancer = ImprovedEnhancer(
            in_channels=in_channels,
            base_channels=features,
            num_upsamples=num_upsamples,
            **kwargs
        )

    def forward(self, x, original_img=None):
        return self.enhancer(x, original_img=original_img)


__all__ = ["ImprovedEnhancer", "SimpleEnhancer"]