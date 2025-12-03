import torch
import torch.nn as nn
from .FeatureAttention import FeatureAttentionModule

class ResNetToFasterRCNNAdapter(nn.Module):
    def __init__(self, in_channels_dict, out_channels=256, detector_cfg=None):
        super().__init__()
        
        # 记录各层的stride信息
        self.feature_strides = {
            'c2': 8,   # ResNet的layer2输出stride=8
            'c3': 16,  # layer3输出stride=16  
            'c4': 32   # layer4输出stride=32
        }
        
        # 各层特征适配器（保持原状）
        self.adapters = nn.ModuleDict({
            'c2': nn.Sequential(
                nn.Conv2d(in_channels_dict['c2'], out_channels, 1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ),
            'c3': nn.Sequential(
                nn.Conv2d(in_channels_dict['c3'], out_channels, 1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ),
            'c4': nn.Sequential(
                nn.Conv2d(in_channels_dict['c4'], out_channels, 1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        })
        
        # 注意力模块（保持原状）
        detector_cfg = detector_cfg or {}
        attention_cfg = detector_cfg.get('attention', {})
        reduction = attention_cfg.get('reduction', 16)
        
        # 确保reduction有效
        if out_channels < reduction:
            reduction = max(1, out_channels // 2)
            print(f"⚠️ 注意：通道数{out_channels}小于reduction{attention_cfg.get('reduction')}，调整为{reduction}")
        
        self.attention_modules = nn.ModuleDict({
            name: FeatureAttentionModule(
                out_channels, 
                reduction=reduction
            )
            for name in ['c2', 'c3', 'c4']
        })
        
        # 特征融合（改进：尺度对齐）
        self.fusion_conv = nn.ModuleDict({
            'c2': nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ),
            'c3': nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels), 
                nn.ReLU(inplace=True)
            ),
            'c4': nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        })
        
        # 添加下采样层用于多尺度特征对齐（可选）
        self.downsample_c2 = nn.MaxPool2d(2, stride=2)  # c2: H/8 → H/16
        self.downsample_c3 = nn.MaxPool2d(2, stride=2)  # c3: H/16 → H/32
        
    def forward(self, features):
        """
        改进版前向传播
        返回：{特征图名称: (特征张量, stride)}
        """
        adapted_features = {}
        
        for name, feature in features.items():
            if name in self.adapters:
                # 1. 通道适配
                adapted = self.adapters[name](feature)
                
                # 2. 注意力增强
                adapted = self.attention_modules[name](adapted)
                
                # 3. 特征融合
                adapted = self.fusion_conv[name](adapted)
                
                # 4. 记录stride信息
                stride = self.feature_strides.get(name, 8)
                adapted_features[name] = adapted
                
                # 调试信息
                if not hasattr(self, '_debug_printed'):
                    print(f"🔍 适配器输出: {name} - 形状: {adapted.shape}, stride: {stride}")
        
        # 设置调试标记
        self._debug_printed = True
        
        return adapted_features
    
    def get_feature_strides(self):
        """获取各特征图的stride信息"""
        return self.feature_strides.copy()