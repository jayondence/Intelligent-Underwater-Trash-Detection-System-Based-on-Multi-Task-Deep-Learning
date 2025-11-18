import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, List, Optional
from torchvision.models import ResNet50_Weights

class SharedEncoder(nn.Module):
    def __init__(self, pretrained: bool = True, freeze_stages: Optional[List[int]] = None):
        """
        共享编码器 - 基于ResNet50的多任务特征提取器
        
        Args:
            pretrained: 是否使用预训练权重
            freeze_stages: 要冻结的阶段列表 [1,2,3,4]，None表示不冻结
        """
        super().__init__()
        
        # 加载预训练的ResNet50骨干网络
        backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # 或者使用最新权重：
        # backbone = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        
        # 1. 初始卷积层
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        
        # 2. 分层特征提取器
        self.layer1 = backbone.layer1  # 输出: [B, 256, H/4, W/4] - 浅层细节特征
        self.layer2 = backbone.layer2  # 输出: [B, 512, H/8, W/8] - 中层特征
        self.layer3 = backbone.layer3  # 输出: [B, 1024, H/16, W/16] - 中深层语义
        self.layer4 = backbone.layer4  # 输出: [B, 2048, H/32, W/32] - 深层语义
        
        # 3. 应用分层冻结策略
        if freeze_stages:
            self._freeze_stages(freeze_stages)
            
        # 记录初始的冻结状态
        self._freeze_info = freeze_stages if freeze_stages else []

    def _freeze_stages(self, stages: List[int]):
        """
        冻结指定的网络阶段
        
        Args:
            stages: 要冻结的阶段列表，如 [3, 4] 表示冻结layer3和layer4
        """
        print(f"冻结阶段: {stages}")
        
        for stage in stages:
            if stage == 1:
                for name, param in self.layer1.named_parameters():
                    param.requires_grad = False
                print(f"  - 冻结 layer1")
            elif stage == 2:
                for name, param in self.layer2.named_parameters():
                    param.requires_grad = False
                print(f"  - 冻结 layer2")
            elif stage == 3:
                for name, param in self.layer3.named_parameters():
                    param.requires_grad = False
                print(f"  - 冻结 layer3")
            elif stage == 4:
                for name, param in self.layer4.named_parameters():
                    param.requires_grad = False
                print(f"  - 冻结 layer4")

    def unfreeze_all(self):
        """解冻所有参数（用于联合训练阶段）"""
        print("解冻所有层")
        for param in self.parameters():
            param.requires_grad = True
        self._freeze_info = []

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入图像张量 [B, 3, H, W]
            
        Returns:
            features: 包含多尺度特征的字典
        """
        # 初始卷积块
        x = self.conv1(x)    # [B, 64, H/2, W/2]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)  # [B, 64, H/4, W/4]
        
        # 分层特征提取
        c1 = self.layer1(x)  # [B, 256, H/4, W/4] - 浅层细节（边缘、纹理）
        c2 = self.layer2(c1) # [B, 512, H/8, W/8] - 中层特征（复杂图案）
        c3 = self.layer3(c2) # [B, 1024, H/16, W/16] - 中深层语义
        c4 = self.layer4(c3) # [B, 2048, H/32, W/32] - 深层语义（高级概念）
        
        # 返回特征字典
        features = {
            'c1': c1,  # 主要服务于增强任务（细节重建）
            'c2': c2,  # 两任务交互区域
            'c3': c3,  # 过渡特征
            'c4': c4,  # 主要服务于检测任务（语义理解）
        }
        
        return features

    def get_output_channels(self) -> Dict[str, int]:
        """
        获取各层输出通道数
        
        Returns:
            通道数字典，用于适配层设计
        """
        return {
            'c1': 256,   # layer1 输出通道
            'c2': 512,   # layer2 输出通道  
            'c3': 1024,  # layer3 输出通道
            'c4': 2048,  # layer4 输出通道
        }

    def get_output_shapes(self, input_shape: tuple) -> Dict[str, tuple]:
        """
        计算给定输入形状时的各层输出形状
        
        Args:
            input_shape: (C, H, W) 或 (B, C, H, W)
            
        Returns:
            各层输出形状字典
        """
        if len(input_shape) == 3:
            C, H, W = input_shape
            B = 1
        else:
            B, C, H, W = input_shape
            
        # 计算各层输出尺寸
        shapes = {
            'c1': (B, 256, H // 4, W // 4),
            'c2': (B, 512, H // 8, W // 8),
            'c3': (B, 1024, H // 16, W // 16), 
            'c4': (B, 2048, H // 32, W // 32),
        }
        
        return shapes

    def get_freeze_info(self) -> List[int]:
        """获取当前的冻结状态"""
        return self._freeze_info.copy()