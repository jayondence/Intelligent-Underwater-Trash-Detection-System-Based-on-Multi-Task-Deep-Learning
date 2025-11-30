# models/multitask_model.py
"""
修复的多任务模型 - 集成FasterRCNN检测头
设计：完整的共享编码器 + FasterRCNN检测头 + 增强头架构
"""

import os
import torch
import torch.nn as nn
from ..backbone.shared_encoder import SharedEncoder
from ..enhancer.enhancer import ImprovedEnhancer
from ..enhancer.En_adapter import FeatureFusionAdapter
from ..detector.De_adapter import ResNetToFasterRCNNAdapter
from ..detector.Detector_head import FasterRCNNHead
from utils.weight_loader import FasterRCNNWeightLoader

class CollaborativeMultiTaskModel(nn.Module,FasterRCNNWeightLoader):
    """
    协作多任务模型 - 完整集成FasterRCNN版本
    关键组件：
    - 共享编码器 (ResNet50)
    - FasterRCNN检测头 (带适配器)
    - 增强头 (带特征融合适配器)
    """
    
    def __init__(self, cfg=None, Enhancer_pretrained_path=None, **kwargs):
        super().__init__()
        
        # 配置处理
        cfg = cfg or {}
        self.cfg = cfg

        backbone_cfg = cfg.get('backbone', {})
        detector_cfg = cfg.get('detector', {})
        enhancer_cfg = cfg.get('enhancer', {})
        self.num_classes = cfg.get('num_classes', 81)  # COCO默认80类+背景

        # 1) 共享编码器
        self.backbone = SharedEncoder(
            pretrained=backbone_cfg.get('pretrained', True),
            freeze_stages=backbone_cfg.get('freeze_stages', None)
        )

        # 获取编码器输出通道信息
        encoder_channels = self.backbone.get_output_channels()

        # 2) 检测路径 - 使用FasterRCNN
        # 2.1 检测适配器 (ResNet特征 → FasterRCNN兼容特征)
        self.detector_adapter = ResNetToFasterRCNNAdapter(
            in_channels_dict=encoder_channels,
            out_channels=detector_cfg.get('adapter_out_channels', 256)
        )

        # 2.2 FasterRCNN检测头
        self.detector_head = FasterRCNNHead(
            num_classes=self.num_classes,
            in_channels=detector_cfg.get('adapter_out_channels', 256),
            detector_cfg=detector_cfg  # ✅ 传递完整配置
        )
        
        # 加载检测头权重
        if detector_cfg.get('load_pretrained', True):
            self._load_pretrained_weights()

        # 3) 增强路径
        # 3.1 特征融合适配器
        adapter_out_channels = enhancer_cfg.get('adapter_out_channels', 256)
        fusion_method = enhancer_cfg.get('fusion_method', 'concat')

        self.feature_adapter = FeatureFusionAdapter(
            out_channels=adapter_out_channels,
            fusion_method=fusion_method
        )

        # 3.2 增强头
        enh_in_ch = adapter_out_channels  # 与适配器输出通道一致
        base_ch = enhancer_cfg.get('base_channels', 32)
        num_ups = enhancer_cfg.get('num_upsamples', 3)
        use_residual = enhancer_cfg.get('use_residual', True)

        self.enhancer = ImprovedEnhancer(
            in_channels=enh_in_ch,
            base_channels=base_ch,
            num_upsamples=num_ups,
            use_residual=use_residual
        )

        # 残差权重初始化
        if 'residual_scale_init' in enhancer_cfg:
            with torch.no_grad():
                self.enhancer.residual_scale.fill_(float(enhancer_cfg['residual_scale_init']))

        # 4) 预训练加载 - 🆕 使用新的权重加载器
        if Enhancer_pretrained_path:
            self._load_pretrained_enhancer_v2(Enhancer_pretrained_path)
            print(f"✅ 增强器预训练权重已加载: {Enhancer_pretrained_path}")

        # 确保参数可训练
        for module in [self.detector_adapter, self.detector_head, self.feature_adapter, self.enhancer]:
            for param in module.parameters():
                param.requires_grad = True

    def _load_pretrained_enhancer_v2(self, pretrained_path):
        """使用新的增强权重加载器加载预训练权重"""
        try:
            from utils.weight_loader import EnhancerWeightLoader
            
            # 创建加载器实例
            loader = EnhancerWeightLoader(verbose=True)
            
            # 加载权重（自动检测模式）
            results = loader.load_weights(self, pretrained_path, load_mode="auto")
            
            # 输出加载结果摘要
            total_loaded = 0
            for module_name, count in results.items():
                if isinstance(count, int):
                    total_loaded += count
                    print(f"✅ {module_name}: 加载了 {count} 个参数")
                elif isinstance(count, dict):
                    # 处理嵌套结果
                    for sub_module, sub_count in count.items():
                        total_loaded += sub_count
                        print(f"✅ {module_name}.{sub_module}: 加载了 {sub_count} 个参数")
            
            print(f"🎉 增强预训练权重加载完成！总共加载了 {total_loaded} 个参数")
            
        except Exception as e:
            print(f"❌ 增强权重加载失败: {e}")

    def forward(self, x: torch.Tensor, targets=None, return_aux: bool = False, training_mode: bool = None):
        """
        前向传播 - 完整FasterRCNN集成版本
        
        参数:
            x: 输入图像 [B, 3, H, W]
            targets: 训练时的目标标注
            return_aux: 是否返回辅助信息
            training_mode: 训练模式兼容参数
            
        返回:
            包含检测结果和增强图像的字典
        """
        # 兼容性处理
        if training_mode is not None:
            return_aux = bool(training_mode)

        batch_size = x.shape[0]
        
        # 1) 编码器特征提取
        encoder_features = self.backbone(x)  # {'c1','c2','c3','c4'}

        # 2) 检测路径
        # 2.1 特征适配
        detector_features = self.detector_adapter(encoder_features)  # {'c2','c3','c4'} → FasterRCNN兼容格式
        
        # 2.2 检测头前向传播
        # 估计图像尺寸 (用于FasterRCNN的ImageList)
        first_feature = next(iter(detector_features.values()))
        h, w = first_feature.shape[-2:]
        estimated_image_size = (h * 8, w * 8)  # 基于特征图尺度估计
        image_sizes = [estimated_image_size] * batch_size
        
        if self.training:
            # 统一逻辑：只要有targets就计算损失，无targets就推理
            if targets is not None:
                # 需要计算损失的模式（训练和验证）
                detection_outputs = self.detector_head(detector_features, image_sizes, targets=targets)
            else:
                raise ValueError("训练或验证模式下需要提供targets")
        else:
            # 真正的推理模式（无targets）
            detection_outputs = self.detector_head(detector_features, image_sizes, targets=None)

        # 3) 增强路径
        fused_features = self.feature_adapter(encoder_features)  # [B, C, H/4, W/4]
        enhanced_img = self.enhancer(fused_features, original_img=x)

        # 基础输出
        if not return_aux:
            return {
                'detections': detection_outputs,
                'enhanced_img': enhanced_img,
                'num_classes': self.num_classes
            }

        # 辅助输出（用于一致性监控和调试）
        with torch.no_grad():
            enhanced_features = self.backbone(enhanced_img.detach())

        original_feats_list = [encoder_features['c2'], encoder_features['c3'], encoder_features['c4']]
        enhanced_feats_list = [enhanced_features['c2'], enhanced_features['c3'], enhanced_features['c4']]

        return {
            'detections': detection_outputs,
            'enhanced_img': enhanced_img,
            'original_features_dict': encoder_features,
            'enhanced_features_dict': enhanced_features,
            'original_features': original_feats_list,
            'enhanced_features': enhanced_feats_list,
            'num_classes': self.num_classes
        }

    def train(self, mode=True):
        """设置模型训练模式"""
        super().train(mode)
        # 确保所有组件都处于正确的模式
        self.backbone.train(mode)
        self.detector_adapter.train(mode)
        self.detector_head.train(mode)
        self.feature_adapter.train(mode)
        self.enhancer.train(mode)
        return self

    def eval(self):
        """设置模型评估模式"""
        return self.train(False)

    def get_trainable_parameters(self):
        """获取可训练参数（用于优化器配置）"""
        params = []
        
        # 编码器参数（可能部分冻结）
        for name, param in self.backbone.named_parameters():
            if param.requires_grad:
                params.append(param)
        
        # 检测适配器参数
        params.extend(self.detector_adapter.parameters())
        
        # 检测头参数
        params.extend(self.detector_head.parameters())
        
        # 特征融合适配器参数
        params.extend(self.feature_adapter.parameters())
        
        # 增强头参数
        params.extend(self.enhancer.parameters())
        
        return params


def create_multitask_model(cfg=None,Enhancer_pretrained_path=None):
    """创建多任务模型工厂函数"""
    try:
        model = CollaborativeMultiTaskModel(
            cfg=cfg, 
            Enhancer_pretrained_path=Enhancer_pretrained_path
        )
        return model
    except Exception as e:
        print(f"创建多任务模型失败: {e}")
        raise



__all__ = ["CollaborativeMultiTaskModel", "create_multitask_model"]