# models/multitask_model.py
"""
修复的多任务模型 - 使用特征融合适配器
设计：增强头仅接收来自编码器的融合特征，不依赖检测neck
"""

import os
import torch
import torch.nn as nn

from models.backbone.shared_encoder import SharedEncoder
from models.detector.neck_head import YoloV7Neck, YoloV7Head
from models.enhancer.enhancer import ImprovedEnhancer
from models.enhancer.En_adapter import FeatureFusionAdapter

class CollaborativeMultiTaskModel(nn.Module):
    """
    协作多任务模型 - 修复版本
    关键改进：增强头通过适配器接收编码器原始特征，不依赖检测优化特征
    """
    
    def __init__(self, cfg=None, pretrained_path=None, training_mode="simulate_pretrain", **kwargs):
        super().__init__()
        
        # 配置处理
        cfg = cfg or {}
        self.cfg = cfg
        self.training_mode_tag = training_mode

        model_cfg = cfg.get('model', {})
        backbone_cfg = model_cfg.get('backbone', {})
        detector_cfg = model_cfg.get('detector', {})
        enhancer_cfg = model_cfg.get('enhancer', {})

        self.num_classes = model_cfg.get('num_classes', 22)

        # 1) 共享编码器
        self.backbone = SharedEncoder(
            pretrained=backbone_cfg.get('pretrained', True),
            freeze_stages=backbone_cfg.get('freeze_stages', None)
        )

        # 2) 检测路径
        self.neck = YoloV7Neck()
        self.det_head = YoloV7Head(
            num_classes=self.num_classes,
            num_anchors=detector_cfg.get('num_anchors', 3)
        )

        # 3) 特征融合适配器 - 新增关键组件
        adapter_out_channels = enhancer_cfg.get('adapter_out_channels', 256)
        fusion_method = enhancer_cfg.get('fusion_method', 'concat')
        
        self.feature_adapter = FeatureFusionAdapter(
            out_channels=adapter_out_channels,
            fusion_method=fusion_method
        )

        # 4) 增强头 - 接收适配器输出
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

        # 5) 预训练加载
        if training_mode == "load_pretrained" and pretrained_path:
            self._load_pretrained_enhancer(pretrained_path)

        # 确保参数可训练
        for module in [self.neck, self.det_head, self.feature_adapter, self.enhancer]:
            for param in module.parameters():
                param.requires_grad = True

    def _load_pretrained_enhancer(self, pretrained_path):
        """加载增强头预训练权重"""
        if os.path.exists(pretrained_path):
            try:
                state = torch.load(pretrained_path, map_location='cpu')
                cur_state = self.enhancer.state_dict()
                matched = {k: v for k, v in state.items() 
                          if k in cur_state and cur_state[k].shape == v.shape}
                if matched:
                    cur_state.update(matched)
                    self.enhancer.load_state_dict(cur_state)
                    print(f"加载增强头预训练权重: {len(matched)}/{len(cur_state)} 参数匹配")
                else:
                    print("增强头预训练权重不匹配")
            except Exception as e:
                print(f"加载增强头预训练失败: {e}")
        else:
            print(f"预训练文件不存在: {pretrained_path}")

    def forward(self, x: torch.Tensor, return_aux: bool = False, training_mode: bool = None):
        """
        前向传播 - 修复版本
        
        关键改进：
        - 增强头通过适配器接收编码器原始特征
        - 不依赖检测neck的优化特征
        - 保持检测路径完整性
        """
        # 兼容性处理
        if training_mode is not None:
            return_aux = bool(training_mode)

        # 1) 编码器特征提取
        encoder_features = self.backbone(x)  # {'c1','c2','c3','c4'}

        # 2) 检测路径
        neck_features = self.neck(encoder_features)  # {'p3','p4','p5'}
        detection_outputs = self.det_head(neck_features)  # [p3_out, p4_out, p5_out]

        # 3) 增强路径 - 关键改进：使用适配器融合编码器特征
        fused_features = self.feature_adapter(encoder_features)  # [B, C, H/4, W/4]
        enhanced_img = self.enhancer(fused_features, original_img=x)

        # 基础输出
        if not return_aux:
            return {
                'preds': detection_outputs,
                'enhanced_img': enhanced_img,
                'num_classes': self.num_classes
            }

        # 辅助输出（用于一致性监控）
        with torch.no_grad():
            enhanced_features = self.backbone(enhanced_img.detach())

        original_feats_list = [encoder_features['c2'], encoder_features['c3'], encoder_features['c4']]
        enhanced_feats_list = [enhanced_features['c2'], enhanced_features['c3'], enhanced_features['c4']]

        return {
            'preds': detection_outputs,
            'enhanced_img': enhanced_img,
            'original_features_dict': encoder_features,
            'enhanced_features_dict': enhanced_features,
            'original_features': original_feats_list,
            'enhanced_features': enhanced_feats_list,
            'num_classes': self.num_classes
        }


def create_multitask_model(cfg=None, training_mode="simulate_pretrain", pretrained_path=None):
    """创建多任务模型工厂函数"""
    try:
        model = CollaborativeMultiTaskModel(
            cfg=cfg, 
            training_mode=training_mode, 
            pretrained_path=pretrained_path
        )
        return model
    except Exception as e:
        print(f"创建多任务模型失败: {e}")
        raise


__all__ = ["CollaborativeMultiTaskModel", "create_multitask_model"]