from models.backbone.shared_encoder import SharedEncoder
from models.enhancer.enhancer import ImprovedEnhancer
from models.enhancer.En_adapter import FeatureFusionAdapter
import torch.nn as nn

class StandaloneEnhancerModel(nn.Module):
    """单独训练增强头的模型 - 完整实现"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        print("🚀 初始化增强预训练模型...")
        
        # 1. 编码器（使用预训练权重）
        self.backbone = SharedEncoder(
            pretrained=True, 
            freeze_stages=config.get('freeze_stages', [3, 4])  # 按计划书冻结深层
        )
        
        # 2. 特征融合适配器
        self.adapter = FeatureFusionAdapter(
            out_channels=config.get('adapter_out_channels', 256),
            fusion_method=config.get('fusion_method', 'concat')
        )
        
        # 3. 增强头（主要训练对象）
        self.enhancer = ImprovedEnhancer(
            in_channels=config.get('adapter_out_channels', 256),
            base_channels=config.get('enhancer_base_channels', 32),
            num_upsamples=config.get('num_upsamples', 3),
            use_residual=config.get('use_residual', True)
        )
        
        print("✅ 模型初始化完成")
        
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入图像 [B, 3, H, W]
        Returns:
            enhanced: 增强后的图像 [B, 3, H, W]
        """
        # 1. 特征提取
        features = self.backbone(x)
        
        # 2. 特征融合
        fused_features = self.adapter(features)
        
        # 3. 图像增强
        enhanced = self.enhancer(fused_features, original_img=x)
        
        return enhanced