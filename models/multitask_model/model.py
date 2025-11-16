"""重构的多任务模型 - 保持接口兼容，整合预训练权重加载"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from models.detector.detector import ImprovedDetectorHead
from models.enhancer.enhancer import ImprovedEnhancer  # 使用改进的增强头

class CollaborativeMultiTaskModel(nn.Module):
    def __init__(self, cfg=None, training_mode="simulate_pretrain", pretrained_path=None):
        super().__init__()
        
        if cfg is None:
            cfg = {}
            
        self.cfg = cfg
        model_cfg = cfg.get('model', {})
        backbone_cfg = cfg.get('backbone', {})
        detector_cfg = cfg.get('detector', {})
        enhancer_cfg = cfg.get('enhancer', {})
        
        # 🎯 使用加强的Backbone
        from models.backbone.backbone import Backbone
        self.backbone = Backbone(
            in_channels=3,
            features=backbone_cfg.get('base_features', 16)
        )
        
        # 🎯 检测头 - 适配backbone输出通道
        detector_in_ch = self.backbone.out_channels  # 自动获取backbone输出通道
        self.detector = ImprovedDetectorHead(
            in_ch=detector_in_ch,
            hidden_ch=detector_cfg.get('hidden_channels', 64),
            num_anchors=detector_cfg.get('num_anchors', 3)
        )
        
        # 🎯 增强头 - 使用改进版本，输入共享特征
        self.enhancer = ImprovedEnhancer(
            in_channels=detector_in_ch,  # 使用backbone输出通道数
            features=enhancer_cfg.get('base_features', 32)
        )
        
        # 🎯 特征适配层 - 确保兼容性
        self.feature_adapter = nn.Identity()  # 现在不需要适配，因为通道匹配
        
        # 🎯 加载预训练增强器权重
        if training_mode == "load_pretrained" and pretrained_path:
            self._load_pretrained_enhancer(pretrained_path)
        
    def _load_pretrained_enhancer(self, pretrained_path):
        """加载预训练增强器权重"""
        if os.path.exists(pretrained_path):
            try:
                pretrained_state = torch.load(pretrained_path)
                self.enhancer.load_state_dict(pretrained_state)
                print(f"✅ 成功加载预训练增强器权重: {pretrained_path}")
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
        
        # 🎯 检测分支 - 接口兼容
        det_feat = self.feature_adapter(final_shared_feat)
        obj_logits, box_reg = self.detector(det_feat)
        
        # 🎯 增强分支 - 使用共享特征和原始图像
        enhanced_img = self.enhancer(final_shared_feat, x)  # 传入原始图像用于残差连接
        
        # 🎯 训练模式返回额外信息 - 接口兼容
        if training_mode:
            # 对增强后的图像也提取特征（用于一致性损失）
            enhanced_features = self.extract_shared_features(enhanced_img.detach())
            
            return {
                'obj_logits': [obj_logits],  # 保持列表格式兼容
                'box_reg': box_reg, 
                'enhanced_img': enhanced_img,
                'original_features': shared_features,
                'enhanced_features': enhanced_features
            }
        else:
            return {
                'obj_logits': [obj_logits],  # 保持列表格式兼容
                'box_reg': box_reg,
                'enhanced_img': enhanced_img
            }

# 🎯 保持向后兼容的工厂函数
def create_multitask_model(cfg=None, training_mode="simulate_pretrain", pretrained_path=None):
    """
    创建多任务模型的工厂函数
    保持与原有直接实例化的兼容性
    """
    return CollaborativeMultiTaskModel(cfg, training_mode, pretrained_path)

# 🎯 保持向后兼容
MultiTaskModel = CollaborativeMultiTaskModel

__all__ = ["CollaborativeMultiTaskModel", "MultiTaskModel", "create_multitask_model"]