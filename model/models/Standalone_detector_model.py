import torch
import torch.nn as nn
import torchvision
import logging

# 引入日志工具 (如果没有配置，默认使用标准logging)
try:
    from utils.logger import get_logger
    logger = get_logger(__name__)
except ImportError:
    logger = logging.getLogger(__name__)

from ..detector.Detector_head import FasterRCNNHead
from ..detector.De_adapter import ResNetToFasterRCNNAdapter
from ..backbone.shared_encoder import SharedEncoder

class FasterRCNNDetectionSystem(nn.Module):
    """
    完整的Faster R-CNN检测系统
    与ResNet编码器集成 - 去除预处理版本
    """
    def __init__(self, encoder, num_classes=81, pretrained=True):
        super().__init__()
        
        # 共享编码器
        self.encoder = encoder
        
        # 获取编码器输出通道信息
        encoder_channels = self.encoder.get_output_channels()
        
        # 适配器
        self.adapter = ResNetToFasterRCNNAdapter(encoder_channels)
        
        # 检测头
        self.detection_head = FasterRCNNHead(num_classes)
        
        # 加载预训练权重
        if pretrained:
            self._load_pretrained_weights()
    
    def _load_pretrained_weights(self):
        """加载预训练权重"""
        try:
            # 使用更新的torchvision API
            weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            pretrained_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
            
            # logger.info("正在初始化 Faster R-CNN 预训练权重...")
            
            # 调用修复后的权重加载方法
            self._load_compatible_weights(pretrained_model)
            
        except Exception as e:
            logger.warning(f"❌ 加载预训练权重失败: {e}")
            logger.info("-> 将使用随机初始化参数")
    
    def _load_compatible_weights(self, pretrained_model):
        """加载兼容的权重部分"""
        try:
            # 1. RPN权重
            self.detection_head.rpn.head.load_state_dict(
                pretrained_model.rpn.head.state_dict()
            )
            
            # 2. ROI Heads权重
            self.detection_head.box_head.load_state_dict(
                pretrained_model.roi_heads.box_head.state_dict()
            )
            
            # 3. Box predictor权重 - 使用非严格模式
            # 注意：类别数不匹配是预期的 (COCO 91 vs TrashCan 23)，不需要报错，也不需要打印一堆警告
            self.detection_head.box_predictor.load_state_dict(
                pretrained_model.roi_heads.box_predictor.state_dict(), 
                strict=False 
            )
            
            logger.info("检测头预训练权重加载成功 (RPN + ROI Head)")
            
        except Exception as e:
            logger.warning(f" 部分权重加载异常: {e}")
    
    def forward(self, images, targets=None):
        """
        前向传播
        """
        # 处理输入格式
        if isinstance(images, list):
            images_tensor = torch.stack(images)
            image_sizes = [img.shape[-2:] for img in images]
        else:
            images_tensor = images
            image_sizes = [images_tensor.shape[-2:]] * images_tensor.shape[0]
        
        # 特征提取
        features = self.encoder(images_tensor)
        
        # 特征适配
        adapted_features = self.adapter(features)
        
        # 检测头前向传播
        if self.training:
            if targets is None:
                raise ValueError("训练模式下需要提供targets")
            losses = self.detection_head(adapted_features, image_sizes, targets)
            return losses
        else:
            detections = self.detection_head(adapted_features, image_sizes)
            return detections


def create_multitask_detector(num_classes=81):
    """创建多任务检测器"""
    
    # 共享编码器
    encoder = SharedEncoder(pretrained=True)
    
    # Faster R-CNN检测系统
    detector = FasterRCNNDetectionSystem(
        encoder=encoder,
        num_classes=num_classes,
        pretrained=True
    )
    
    return detector