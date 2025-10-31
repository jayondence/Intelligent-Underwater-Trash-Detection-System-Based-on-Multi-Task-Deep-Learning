"""带特征共享的多任务模型"""
import torch
import torch.nn as nn
from models.detector.simple_detector import SimpleDetectorHead
from models.enhancer.simple_enhancer import SimpleEnhancer

class CollaborativeMultiTaskModel(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        
        if cfg is None:
            cfg = {}
            
        self.cfg = cfg
        model_cfg = cfg.get('model', {})
        backbone_cfg = cfg.get('backbone', {})
        detector_cfg = cfg.get('detector', {})
        enhancer_cfg = cfg.get('enhancer', {})
        
        # 共享的特征提取层
        self.shared_conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # 检测头 - 使用正确的输入通道数
        detector_in_ch = detector_cfg.get('in_channels', 32)  # 应该是32，不是16
        self.detector = SimpleDetectorHead(
            in_ch=detector_in_ch,  # 改为32
            hidden_ch=detector_cfg.get('hidden_channels', 32)
        )
        
        # 增强头
        self.enhancer = SimpleEnhancer(
            in_channels=enhancer_cfg.get('in_channels', 3),
            features=enhancer_cfg.get('base_features', 32)
        )
        
        # 移除或修正特征适配层
        # 如果检测头输入是32通道，就不需要适配层
        # 如果需要降维，确保正确使用
        if detector_in_ch != 32:
            self.feature_adapter = nn.Conv2d(32, detector_in_ch, 1)
        else:
            self.feature_adapter = nn.Identity()  # 恒等映射
        
    def extract_shared_features(self, x):
        """提取共享特征"""
        features = []
        x = self.shared_conv[0](x)  # 第一层卷积
        features.append(x)
        x = self.shared_conv[1](x)  # ReLU
        x = self.shared_conv[2](x)  # 第二层卷积  
        features.append(x)
        x = self.shared_conv[3](x)  # ReLU
        features.append(x)
        return features
        
    def forward(self, x, training_mode=False):
        """
        前向传播
        """
        # 提取共享特征
        shared_features = self.extract_shared_features(x)
        final_shared_feat = shared_features[-1]
        
        # 检测分支 - 正确使用适配层
        det_feat = self.feature_adapter(final_shared_feat)
        obj_logits, box_reg = self.detector(det_feat)
        
        # 增强分支
        enhanced_img = self.enhancer(x)
        
        # 如果是训练模式，返回特征用于协同损失
        if training_mode:
            # 对增强后的图像也提取特征
            enhanced_features = self.extract_shared_features(enhanced_img)
            
            return {
                'obj_logits': obj_logits,
                'box_reg': box_reg, 
                'enhanced_img': enhanced_img,
                'original_features': shared_features,
                'enhanced_features': enhanced_features
            }
        else:
            return {
                'obj_logits': obj_logits,
                'box_reg': box_reg,
                'enhanced_img': enhanced_img
            }

# 保持向后兼容
MultiTaskModel = CollaborativeMultiTaskModel

__all__ = ["CollaborativeMultiTaskModel", "MultiTaskModel"]