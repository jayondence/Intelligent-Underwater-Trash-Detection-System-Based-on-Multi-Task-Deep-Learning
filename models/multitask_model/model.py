"""重构的多任务模型 - 充分利用配置信息"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from models.detector.detector import ImprovedDetectorHead
from models.enhancer.enhancer import ImprovedEnhancer

class CollaborativeMultiTaskModel(nn.Module):
    def __init__(self, cfg=None, training_mode="simulate_pretrain", pretrained_path=None):
        super().__init__()
        
        if cfg is None:
            cfg = {}
            
        self.cfg = cfg
        self.training_mode = training_mode
        
        # 🎯 正确读取配置层级
        model_cfg = cfg.get('model', {})
        backbone_cfg = model_cfg.get('backbone', {})
        detector_cfg = model_cfg.get('detector', {})
        enhancer_cfg = model_cfg.get('enhancer', {})
        
        # 🎯 从配置获取关键参数
        self.num_classes = model_cfg.get('num_classes', 22)
        input_channels = model_cfg.get('input_channels', 3)
        
        # 🎯 使用加强的Backbone - 传递所有配置参数
        from models.backbone.shared_encoder import Backbone
        self.backbone = Backbone(
            in_channels=input_channels,
            features=backbone_cfg.get('base_features', 16)
        )
        
        # 🎯 检测头 - 使用配置的所有参数
        detector_in_ch = self.backbone.out_channels
        self.detector = ImprovedDetectorHead(
            in_ch=detector_in_ch,
            hidden_ch=detector_cfg.get('hidden_channels', 64),
            num_anchors=detector_cfg.get('num_anchors', 1),
            num_classes=self.num_classes,
            dropout_rate=detector_cfg.get('dropout_rate', 0.1)
        )
        
        # 🎯 增强头 - 使用配置的所有参数
        self.enhancer = ImprovedEnhancer(
            in_channels=detector_in_ch,  # 使用backbone输出通道数
            features=enhancer_cfg.get('base_features', 32),
            use_residual=enhancer_cfg.get('use_residual', True)
        )
        
        # 🎯 特征适配层
        self.feature_adapter = nn.Identity()
        
        # 🎯 加载预训练增强器权重
        if training_mode == "load_pretrained" and pretrained_path:
            self._load_pretrained_enhancer(pretrained_path)
        
    def _load_pretrained_enhancer(self, pretrained_path):
        """加载预训练增强器权重"""
        if os.path.exists(pretrained_path):
            try:
                pretrained_state = torch.load(pretrained_path)
                # 🎯 兼容性加载：只加载匹配的权重
                enhancer_state = self.enhancer.state_dict()
                
                # 过滤出匹配的权重
                matched_weights = {}
                for k, v in pretrained_state.items():
                    if k in enhancer_state and enhancer_state[k].shape == v.shape:
                        matched_weights[k] = v
                
                if matched_weights:
                    enhancer_state.update(matched_weights)
                    self.enhancer.load_state_dict(enhancer_state)
                    print(f"✅ 成功加载预训练增强器权重: {len(matched_weights)}/{len(enhancer_state)} 参数")
                else:
                    print("⚠️ 没有找到匹配的预训练权重")
                    
            except Exception as e:
                print(f"⚠️ 预训练权重加载失败: {e}")
        else:
            print(f"⚠️ 预训练权重文件不存在: {pretrained_path}")
        
    def extract_shared_features(self, x):
        """提取共享特征 - 接口兼容"""
        features = []
        
        # 🎯 逐步提取特征，保持与原有接口兼容
        x = self.backbone.features[0:3](x)  # 第一阶段
        features.append(x)
        
        x = self.backbone.features[3:6](x)  # 第二阶段
        features.append(x)
        
        x = self.backbone.features[6:](x)   # 剩余阶段
        features.append(x)
        
        return features
        
    def forward(self, x, training_mode=False):
        """
        前向传播 - 保持接口完全兼容
        """
        # 🎯 提取共享特征
        shared_features = self.extract_shared_features(x)
        final_shared_feat = shared_features[-1]
        
        # 🎯 检测分支
        det_feat = self.feature_adapter(final_shared_feat)
        obj_logits, cls_logits, box_reg = self.detector(det_feat)
        
        # 🎯 增强分支 - 使用共享特征和原始图像
        enhanced_img = self.enhancer(final_shared_feat, x)
        
        # 🎯 训练模式返回额外信息
        if training_mode:
            # 对增强后的图像也提取特征（用于一致性损失）
            enhanced_features = self.extract_shared_features(enhanced_img.detach())
            
            return {
                'obj_logits': [obj_logits],
                'cls_logits': [cls_logits],
                'box_reg': box_reg, 
                'enhanced_img': enhanced_img,
                'original_features': shared_features,
                'enhanced_features': enhanced_features,
                'num_classes': self.num_classes  # 🎯 传递类别数信息
            }
        else:
            return {
                'obj_logits': [obj_logits],
                'cls_logits': [cls_logits],
                'box_reg': box_reg,
                'enhanced_img': enhanced_img,
                'num_classes': self.num_classes  # 🎯 传递类别数信息
            }

# 🎯 保持向后兼容的工厂函数
def create_multitask_model(cfg=None, training_mode="simulate_pretrain", pretrained_path=None):
    """
    创建多任务模型的工厂函数
    """
    return CollaborativeMultiTaskModel(cfg, training_mode, pretrained_path)

# 🎯 保持向后兼容
MultiTaskModel = CollaborativeMultiTaskModel

__all__ = ["CollaborativeMultiTaskModel", "MultiTaskModel", "create_multitask_model"]