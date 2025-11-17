"""优化的检测头模块 - 支持配置参数"""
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
    """改进的检测头 - 支持配置参数"""
    
    def __init__(self, in_ch=32, hidden_ch=None, num_anchors=1, num_classes=22, dropout_rate=0.1, **kwargs):
        super().__init__()
        
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # 🎯 动态计算特征增强通道数
        if hidden_ch is not None:
            enhanced_ch = hidden_ch
        else:
            enhanced_ch = max(in_ch // 2, 64)
        
        # 🎯 特征增强模块 - 使用配置的dropout率
        self.feature_enhance = nn.Sequential(
            ConvBNSiLU(in_ch, enhanced_ch, 3),
            ConvBNSiLU(enhanced_ch, enhanced_ch, 3),
            nn.Dropout(dropout_rate),  # 🎯 使用配置的dropout率
            ConvBNSiLU(enhanced_ch, in_ch, 1),
        )
        
        # 🎯 多任务预测头
        self.obj_branch = nn.Sequential(
            ConvBNSiLU(in_ch, in_ch//2, 1),
            nn.Conv2d(in_ch//2, num_anchors, 1)
        )

        self.cls_branch = nn.Sequential(
            ConvBNSiLU(in_ch, in_ch//2, 1),
            nn.Conv2d(in_ch//2, num_classes, 1)  # 🎯 使用配置的类别数
        )
        
        self.box_branch = nn.Sequential(
            ConvBNSiLU(in_ch, in_ch//2, 1),
            nn.Conv2d(in_ch//2, 4, 1)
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
        前向传播
        """
        # 特征增强
        enhanced_feat = self.feature_enhance(feat)
        
        # 多分支预测
        obj_logits = self.obj_branch(enhanced_feat)
        cls_logits = self.cls_branch(enhanced_feat)
        box_reg = self.box_branch(enhanced_feat)
        
        return obj_logits, cls_logits, box_reg

# 🎯 保持向后兼容
SimpleDetectorHead = ImprovedDetectorHead

__all__ = ["ImprovedDetectorHead", "SimpleDetectorHead", "ConvBNSiLU"]