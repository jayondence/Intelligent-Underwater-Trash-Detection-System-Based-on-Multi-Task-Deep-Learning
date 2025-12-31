import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.enhancement_config import EnhancementConfig
from algorigm.models.Pretrain_enhancement_model.enhancement_head import (
    AdaptiveUNetEnhancementHead, 
    SimpleAdaptiveEnhancementHead, 
    EnhancedEnhancementLoss,
    FeatureFusionAdapter,
    DepthwiseSeparableFeatureFusionAdapter,
    HighResolutionBypass,          # 新增
    AdaptiveResolutionFusion       # 新增
)


class FrozenResNetEnhancementModel(nn.Module):
    """
    增强模型 - 重构版：支持高分辨率旁路
    保持原有接口完全兼容
    """
    
    def __init__(self):
        super().__init__()
        
        print("=" * 60)
        print("增强模型 - 重构版（带高分辨率旁路）")
        print("=" * 60)
        
        # 1. 创建ResNet50主干（保持不变）
        from torchvision.models import resnet50
        from torchvision.models import ResNet50_Weights
        
        full_resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        
        self.conv1 = nn.Sequential(
            full_resnet.conv1,
            full_resnet.bn1,
            full_resnet.relu,
            full_resnet.maxpool
        )
        
        self.layer1 = full_resnet.layer1
        self.layer2 = full_resnet.layer2
        self.layer3 = full_resnet.layer3
        self.layer4 = full_resnet.layer4
        
        # 冻结参数
        if EnhancementConfig.FREEZE_BACKBONE:
            for module in [self.conv1, self.layer1, self.layer2, self.layer3, self.layer4]:
                for param in module.parameters():
                    param.requires_grad = False
            print("Backbone已冻结")
        
        # 2. 高清旁路模块（新增）
        self.use_hr_bypass = EnhancementConfig.USE_HR_BYPASS
        if self.use_hr_bypass:
            hr_config = EnhancementConfig.get_hr_bypass_config()
            self.hr_bypass = HighResolutionBypass(
                output_channels=hr_config['channels'],
                resolution=hr_config['resolution']
            )
            self.resolution_fusion = AdaptiveResolutionFusion(
                semantic_channels=256,
                hr_channels=hr_config['channels']
            )
            print("✅ 高分辨率旁路已启用")
        else:
            print("❌ 高分辨率旁路未启用")
        
        # 3. 统一适配器（保持不变）
        if EnhancementConfig.USE_LIGHT_ADAPTER:
            print("使用轻量级适配器")
            self.feature_adapter = DepthwiseSeparableFeatureFusionAdapter(
                fusion_method='concat',
                output_channels=256
            )
        else:
            print("使用标准适配器")
            self.feature_adapter = FeatureFusionAdapter(
                fusion_method='concat',
                output_channels=256
            )
        
        # 4. 增强头（统一使用工厂函数）
        from algorigm.models.Pretrain_enhancement_model.enhancement_head import create_adaptive_enhancement_head
        
        self.enhancement_head = create_adaptive_enhancement_head(
            input_channels=256,
            use_hr_bypass=self.use_hr_bypass
        )
        print(f"使用增强头: {self.enhancement_head.__class__.__name__}")
        
        # 5. 损失函数（修复配置）
        self.pixel_loss = nn.L1Loss()
        self.use_perceptual_loss = EnhancementConfig.USE_PERCEPTUAL_LOSS
        self.use_gradient_loss = EnhancementConfig.USE_GRADIENT_LOSS
        
        print(f"\n损失配置:")
        print(f"  使用感知损失: {self.use_perceptual_loss}")
        print(f"  使用梯度损失: {self.use_gradient_loss}")
        
        # 统一权重配置（修复冲突）
        perceptual_weight = EnhancementConfig.PERCEPTUAL_LOSS_WEIGHT
        gradient_weight = EnhancementConfig.GRADIENT_LOSS_WEIGHT
        
        if self.use_perceptual_loss or self.use_gradient_loss:
            print("使用增强损失函数")
            try:
                self.enhancement_loss = EnhancedEnhancementLoss(
                    use_perceptual_loss=self.use_perceptual_loss,
                    use_gradient_loss=self.use_gradient_loss,
                    perceptual_weight=perceptual_weight,
                    gradient_weight=gradient_weight,
                    vgg_layers=['relu2_2', 'relu3_3'],  # 简化配置
                    device=EnhancementConfig.DEVICE
                )
            except Exception as e:
                print(f"警告: 无法加载增强损失: {e}")
                print("将仅使用L1像素损失")
                self.enhancement_loss = None
        else:
            print("仅使用L1像素损失")
            self.enhancement_loss = None
        
        # 6. 模型复杂度分析
        self._analyze_complexity()
        
        print("✅ 模型初始化完成")
        print("=" * 60)
    
    def _analyze_complexity(self):
        """分析模型复杂度和计算开销"""
        print("\n" + "=" * 60)
        print("模型复杂度分析")
        print("=" * 60)
        
        total_params = 0
        trainable_params = 0
        
        # 统计各模块参数量
        modules = {
            'ResNet主干': [self.conv1, self.layer1, self.layer2, self.layer3, self.layer4],
            '特征适配器': [self.feature_adapter],
            '增强头': [self.enhancement_head],
        }
        
        if self.use_hr_bypass:
            modules['高清旁路'] = [self.hr_bypass]
            modules['分辨率融合'] = [self.resolution_fusion]
        
        for name, module_list in modules.items():
            module_params = 0
            for module in module_list:
                module_params += sum(p.numel() for p in module.parameters())
            
            # 可训练参数（只统计requires_grad=True的）
            trainable_module_params = 0
            for module in module_list:
                trainable_module_params += sum(p.numel() for p in module.parameters() if p.requires_grad)
            
            total_params += module_params
            trainable_params += trainable_module_params
            
            print(f"{name}: {module_params:,} 参数 ({trainable_module_params:,} 可训练)")
        
        print(f"\n总计: {total_params:,} 参数")
        print(f"可训练参数: {trainable_params:,}")
        
        # 计算开销估算（FLOPs）
        self._estimate_computation_cost()
        
        print("=" * 60)
    
    def _estimate_computation_cost(self):
        """估算计算开销（简化版本）"""
        print("\n计算开销估算（批大小=8，输入=270×480）:")
        
        # ResNet主干（冻结）计算量
        resnet_flops = 4.1e9  # ResNet50约4.1G FLOPs
        
        # 特征适配器计算量
        adapter_flops = 0.2e9  # 约200M FLOPs
        
        # 增强头计算量
        head_flops = 0.5e9  # 约500M FLOPs
        
        base_flops = resnet_flops + adapter_flops + head_flops
        print(f"基础模型: {base_flops/1e9:.1f} GFLOPs")
        
        # 高清旁路额外计算量
        if self.use_hr_bypass:
            # 轻量化旁路：两个小卷积
            hr_flops = 0.05e9  # 约50M FLOPs
            # 分辨率融合
            fusion_flops = 0.1e9  # 约100M FLOPs
            total_flops = base_flops + hr_flops + fusion_flops
            
            print(f"高清旁路: {hr_flops/1e9:.1f} GFLOPs")
            print(f"分辨率融合: {fusion_flops/1e9:.1f} GFLOPs")
            print(f"总计（带旁路）: {total_flops/1e9:.1f} GFLOPs")
            print(f"开销增加: {(total_flops - base_flops)/base_flops*100:.1f}%")
        else:
            print(f"总计（无旁路）: {base_flops/1e9:.1f} GFLOPs")
    
    def forward(self, raw_images):
        """
        前向传播 - 修复版
        """
        input_size = raw_images.shape[-2:]  # 原始尺寸
        
        # 1. 提取高分辨率特征（如果启用）
        if self.use_hr_bypass:
            hr_features = self.hr_bypass(raw_images)
            hr_size = hr_features.shape[-2:]
        
        # 2. 提取ResNet特征
        x = self.conv1(raw_images)
        c1 = self.layer1(x)  # [B, 256, H/4, W/4]
        c4 = self.layer4(self.layer3(self.layer2(c1)))  # [B, 2048, H/32, W/32]
        
        # 3. 适配器融合ResNet特征
        features_dict = {'c1': c1, 'c4': c4}
        semantic_features = self.feature_adapter(features_dict)  # [B, 256, H/4, W/4]
        
        # 4. 高分辨率特征融合
        if self.use_hr_bypass:
            # 调整语义特征分辨率以匹配高清特征
            if semantic_features.shape[-2:] != hr_features.shape[-2:]:
                semantic_features = F.interpolate(
                    semantic_features,
                    size=hr_features.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
            
            # 特征融合
            fused_features = self.resolution_fusion(semantic_features, hr_features)
        else:
            fused_features = semantic_features
        
        # 5. 增强处理
        enhanced = self.enhancement_head(fused_features, target_size=input_size)
        enhanced = torch.clamp(enhanced, 0, 1)
        
        return enhanced
    
    def compute_loss(self, enhanced_images, reference_images, raw_images=None):
        """计算损失 - 保持接口兼容"""
        if enhanced_images.shape[-2:] != reference_images.shape[-2:]:
            enhanced_images = F.interpolate(
                enhanced_images,
                size=reference_images.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
        
        if hasattr(self, 'enhancement_loss') and self.enhancement_loss is not None:
            total_loss, loss_dict = self.enhancement_loss(enhanced_images, reference_images)
        else:
            pixel_loss = self.pixel_loss(enhanced_images, reference_images)
            total_loss = pixel_loss
            loss_dict = {
                'pixel_loss': pixel_loss,
                'perceptual_loss': torch.tensor(0.0).to(enhanced_images.device),
                'gradient_loss': torch.tensor(0.0).to(enhanced_images.device),
                'total_loss': total_loss
            }
        
        return total_loss, loss_dict
    
    # ========== 保持所有原有接口方法不变 ==========
    
    def get_adapters(self):
        """获取所有适配器模块（用于权重加载）"""
        adapters = {
            'feature_adapter': self.feature_adapter,
            'enhancement_head': self.enhancement_head
        }
        
        if self.use_hr_bypass:
            adapters['hr_bypass'] = self.hr_bypass
            adapters['resolution_fusion'] = self.resolution_fusion
        
        return adapters
    
    def get_trainable_parameters(self):
        """获取可训练参数"""
        trainable_params = []
        
        if not EnhancementConfig.FREEZE_BACKBONE:
            for module in [self.conv1, self.layer1, self.layer2, self.layer3, self.layer4]:
                for param in module.parameters():
                    if param.requires_grad:
                        trainable_params.append(param)
        
        # 适配器参数
        for param in self.feature_adapter.parameters():
            trainable_params.append(param)
        
        # 增强头参数
        for param in self.enhancement_head.parameters():
            trainable_params.append(param)
        
        # 高清旁路参数（如果启用）
        if self.use_hr_bypass:
            for param in self.hr_bypass.parameters():
                trainable_params.append(param)
            for param in self.resolution_fusion.parameters():
                trainable_params.append(param)
        
        return trainable_params
    
    def get_enhancement_head_state_dict(self):
        """获取增强头状态字典（保持兼容性）"""
        return self.enhancement_head.state_dict()
    
    def get_adapter_state_dict(self):
        """获取适配器状态字典（新增高清旁路）"""
        state_dict = {
            'feature_adapter': self.feature_adapter.state_dict(),
        }
        
        if self.use_hr_bypass:
            state_dict['hr_bypass'] = self.hr_bypass.state_dict()
            state_dict['resolution_fusion'] = self.resolution_fusion.state_dict()
        
        return state_dict
    
    def get_full_state_dict(self):
        """获取完整状态字典（用于保存）"""
        state_dict = {
            'backbone': {
                'conv1': self.conv1.state_dict(),
                'layer1': self.layer1.state_dict(),
                'layer2': self.layer2.state_dict(),
                'layer3': self.layer3.state_dict(),
                'layer4': self.layer4.state_dict(),
            },
            'feature_adapter': self.feature_adapter.state_dict(),
            'enhancement_head': self.enhancement_head.state_dict(),
            'config': {
                'fusion_method': 'concat',
                'output_channels': 256,
                'freeze_backbone': EnhancementConfig.FREEZE_BACKBONE,
                'use_simple_enhancement': EnhancementConfig.USE_SIMPLE_ENHANCEMENT_HEAD,
                'use_hr_bypass': self.use_hr_bypass,
                'hr_resolution': EnhancementConfig.HR_BYPASS_RESOLUTION if self.use_hr_bypass else None,
            }
        }
        
        if self.use_hr_bypass:
            state_dict['hr_bypass'] = self.hr_bypass.state_dict()
            state_dict['resolution_fusion'] = self.resolution_fusion.state_dict()
        
        return state_dict
    
    def load_state_dict(self, state_dict, strict=True):
        """加载状态字典 - 增强版（兼容高清旁路）"""
        # 分离高清旁路权重
        hr_bypass_weights = None
        fusion_weights = None
        
        if 'hr_bypass' in state_dict:
            hr_bypass_weights = state_dict.pop('hr_bypass')
        if 'resolution_fusion' in state_dict:
            fusion_weights = state_dict.pop('resolution_fusion')
        
        # 加载主模型权重
        super().load_state_dict(state_dict, strict)
        
        # 加载高清旁路权重（如果存在且启用）
        if self.use_hr_bypass and hr_bypass_weights is not None:
            self.hr_bypass.load_state_dict(hr_bypass_weights)
            print("✅ 加载高清旁路权重")
        
        if self.use_hr_bypass and fusion_weights is not None:
            self.resolution_fusion.load_state_dict(fusion_weights)
            print("✅ 加载分辨率融合权重")


def create_enhancement_model():
    """创建增强模型 - 保持接口兼容"""
    model = FrozenResNetEnhancementModel()
    return model