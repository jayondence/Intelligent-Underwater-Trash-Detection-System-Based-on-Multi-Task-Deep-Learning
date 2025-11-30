# models/adapters/feature_fusion_adapter.py
"""
特征融合适配器 - 将编码器特征适配为增强头输入
设计原理：按照计划书融合浅层细节(c1)和深层语义(c4)特征

输入: 编码器特征字典 {'c1','c2','c3','c4'}
输出: 融合后的特征 [B, out_channels, H/4, W/4]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureFusionAdapter(nn.Module):
    """
    特征融合适配器 - 修复版本
    
    功能：
    - 融合浅层细节特征(c1)和深层语义特征(c4)
    - 确保输出通道数与增强头输入通道数匹配
    - 保持特征空间尺寸不变(H/4, W/4)
    
    设计原理：
    - c1(256通道): 包含边缘、纹理等重建关键信息
    - c4(2048通道): 包含高级语义信息，指导有意义的增强
    - 融合两者实现计划书中的"特征级协同"
    """
    
    def __init__(self, out_channels: int = 256, fusion_method: str = 'concat'):
        """
        初始化特征融合适配器
        
        Args:
            out_channels: 输出通道数，应与增强头输入通道一致
            fusion_method: 特征融合方法，支持 'concat' 或 'add'
        """
        super().__init__()
        self.out_channels = out_channels
        self.fusion_method = fusion_method
        
        # 浅层特征投影 (c1: 256通道 → 64通道)
        #此处将c1修改为96通道
        # 保留部分细节信息，减少参数量的同时保持重建能力
        #在c1层增加BatchNorm和ReLU
        self.c1_proj = nn.Sequential(nn.Conv2d(256, 96, kernel_size=1, bias=False),
                       nn.BatchNorm2d(96), # 建议加上BN，训练更稳
                       nn.ReLU(inplace=True)
        )
        
        # 深层特征投影 (c4: 2048通道 → 目标通道)
        # 分步压缩：2048 → 512 → (out_channels-64)
        self.c4_proj = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=1, bias=False),      # 第一步压缩
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, out_channels - 96, kernel_size=1, bias=False)  # 第二步压缩
        )
        
        # 融合后处理卷积
        # 输入通道数取决于融合方法
        if fusion_method == 'concat':
            # 拼接融合: 64 + (out_channels-64) = out_channels
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        elif fusion_method == 'add':
            # 加法融合: 需要确保c1和c4投影后通道数相同
            self.c1_proj = nn.Conv2d(256, out_channels, kernel_size=1, bias=False)
            self.c4_proj = nn.Sequential(
                nn.Conv2d(2048, 512, kernel_size=1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, out_channels, kernel_size=1, bias=False)
            )
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            raise ValueError(f"不支持的融合方法: {fusion_method}")
        
        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化卷积层权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, features: dict) -> torch.Tensor:
        """
        前向传播 - 特征融合
        
        Args:
            features: 编码器输出特征字典，必须包含 'c1' 和 'c4'
                - c1: [B, 256, H/4, W/4] 浅层细节特征
                - c4: [B, 2048, H/32, W/32] 深层语义特征
                
        Returns:
            fused_features: [B, out_channels, H/4, W/4] 融合后的特征
        """
        # 提取浅层和深层特征
        c1 = features['c1']  # 浅层细节: [B, 256, H/4, W/4]
        c4 = features['c4']  # 深层语义: [B, 2048, H/32, W/32]
        
        # 投影浅层特征 - 降低通道数，保留关键细节
        c1_proj = self.c1_proj(c1)  # [B, 64, H/4, W/4]
        
        # 处理深层特征 - 上采样并投影
        c4_up = F.interpolate(
            c4, 
            size=c1.shape[2:], 
            mode='bilinear', 
            align_corners=False
        )  # [B, 2048, H/4, W/4]
        c4_proj = self.c4_proj(c4_up)  # [B, out_channels-64, H/4, W/4]
        
        # 特征融合
        if self.fusion_method == 'concat':
            # 拼接融合: 结合细节和语义信息
            fused = torch.cat([c1_proj, c4_proj], dim=1)  # [B, out_channels, H/4, W/4]
        elif self.fusion_method == 'add':
            # 加法融合: 特征叠加
            fused = c1_proj + c4_proj  # [B, out_channels, H/4, W/4]
        else:
            raise ValueError(f"不支持的融合方法: {self.fusion_method}")
        
        # 融合后处理 - 整合特征信息
        output = self.fusion_conv(fused)  # [B, out_channels, H/4, W/4]
        
        return output


class EnhancerInputAdapter(FeatureFusionAdapter):
    """
    增强头输入适配器 - 兼容性封装
    
    保持与原有接口一致，专门为增强头提供适配后的特征输入
    """
    pass

# 导出模块
__all__ = [
    "FeatureFusionAdapter", 
    "EnhancerInputAdapter"
]


if __name__ == "__main__":
    """
    适配器测试代码
    """
    
    # 测试特征融合适配器
    def test_feature_fusion_adapter():
        print("🧪 测试特征融合适配器...")
        
        # 创建模拟输入
        batch_size = 2
        features = {
            'c1': torch.randn(batch_size, 256, 40, 40),   # 浅层特征
            'c2': torch.randn(batch_size, 512, 20, 20),   # 中层特征
            'c3': torch.randn(batch_size, 1024, 10, 10),  # 中深层特征
            'c4': torch.randn(batch_size, 2048, 5, 5)     # 深层特征
        }
        
        # 测试完整适配器
        adapter = FeatureFusionAdapter(out_channels=256, fusion_method='concat')
        output = adapter(features)
        
        print(f"✅ 输入特征:")
        for key, value in features.items():
            print(f"   {key}: {value.shape}")
        print(f"✅ 输出特征: {output.shape}")
        print(f"✅ 适配器参数: {sum(p.numel() for p in adapter.parameters()):,}")
    
    # 运行测试
    if test_feature_fusion_adapter():
        print("🎉 所有测试通过！特征融合适配器工作正常。")