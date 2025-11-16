"""优化的检测头模块 - 保持接口兼容"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBNSiLU(nn.Module):
    """YOLOv7风格的基础卷积块: Conv + BatchNorm + SiLU"""
    def __init__(self, in_ch, out_ch, kernel_size=1, stride=1):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class ImprovedDetectorHead(nn.Module):
    """改进的检测头 - 适配加强的Backbone"""
    
    def __init__(self, in_ch=32, hidden_ch=None, num_anchors=1, **kwargs):
        super().__init__()
        
        # 🎯 动态计算特征增强通道数，适配不同backbone输出
        if hidden_ch is not None:
            enhanced_ch = hidden_ch
        else:
            # 根据输入通道数自适应计算
            enhanced_ch = max(in_ch // 2, 64)  # 确保最小通道数
        
        # 特征增强模块 - 适配更强的backbone特征
        self.feature_enhance = nn.Sequential(
            ConvBNSiLU(in_ch, enhanced_ch, 3),
            ConvBNSiLU(enhanced_ch, enhanced_ch, 3),
            nn.Dropout(0.1),
            ConvBNSiLU(enhanced_ch, in_ch, 1),  # 降维回原始通道数
        )
        
        # 🎯 多任务预测头 - 保持原有接口
        self.obj_branch = nn.Sequential(
            ConvBNSiLU(in_ch, in_ch//2, 1),
            nn.Conv2d(in_ch//2, num_anchors, 1)    # 物体性预测
        )
        
        self.box_branch = nn.Sequential(
            ConvBNSiLU(in_ch, in_ch//2, 1),
            nn.Conv2d(in_ch//2, 4, 1)              # 边界框回归 (x, y, w, h)
        )
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """改进的权重初始化策略"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, feat):
        """
        前向传播 - 保持接口完全兼容
        参数:
            feat: 输入特征图 [B, C, H, W]
        返回:
            obj_logits: 物体性预测 [B, 1, H, W]
            box_reg: 边界框回归 [B, 4, H, W]
        """
        # 特征增强
        enhanced_feat = self.feature_enhance(feat)
        
        # 多分支预测 - 接口完全兼容
        obj_logits = self.obj_branch(enhanced_feat)
        box_reg = self.box_branch(enhanced_feat)
        
        return obj_logits, box_reg

# 🎯 保持向后兼容
SimpleDetectorHead = ImprovedDetectorHead

__all__ = ["ImprovedDetectorHead", "SimpleDetectorHead", "ConvBNSiLU"]