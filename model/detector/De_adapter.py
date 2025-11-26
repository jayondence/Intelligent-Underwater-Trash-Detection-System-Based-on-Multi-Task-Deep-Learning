import torch
import torch.nn as nn
from .FeatureAttention import FeatureAttentionModule

class ResNetToFasterRCNNAdapter(nn.Module):
    """
    ResNet编码器到Faster R-CNN检测头的适配器
    确保输出格式与Faster R-CNN兼容
    """
    def __init__(self, in_channels_dict, out_channels=256,detector_cfg=None):
        super().__init__()
        
        # 各层特征适配器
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
        
        detector_cfg = detector_cfg or {}
        attention_cfg = detector_cfg.get('attention', {})
        self.attention_modules = nn.ModuleDict({
            name: FeatureAttentionModule(
                out_channels, 
                reduction=attention_cfg.get('reduction', 16)  # ✅ 从配置加载
            )
            for name in ['c2', 'c3', 'c4']
        })
        
        # 特征融合
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features):
        """
        输入: ResNet的多尺度特征字典
        输出: 特征字典，与Faster R-CNN兼容
        """
        adapted_features = {}
        
        for name, feature in features.items():
            if name in self.adapters:
                adapted = self.adapters[name](feature)
                adapted = self.attention_modules[name](adapted)
                adapted = self.fusion_conv(adapted)
                adapted_features[name] = adapted
        
        # 返回字典而不是列表
        return adapted_features  # {'c2': tensor, 'c3': tensor, 'c4': tensor}