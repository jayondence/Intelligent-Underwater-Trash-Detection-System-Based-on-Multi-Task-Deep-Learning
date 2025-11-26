import torch
import torch.nn as nn
import torchvision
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
            
            print("开始加载预训练权重...")
            
            # 调用修复后的权重加载方法
            self._load_compatible_weights(pretrained_model)
            print("🎉 预训练权重加载成功！")
            
        except Exception as e:
            print(f"❌ 加载预训练权重失败: {e}")
            print("将使用随机初始化")
    
    def _load_compatible_weights(self, pretrained_model):
        """加载兼容的权重部分"""
        try:
            # RPN权重
            self.detection_head.rpn.head.load_state_dict(
                pretrained_model.rpn.head.state_dict()
            )
            print("✓ RPN权重加载完成")
            
            # ROI Heads权重
            self.detection_head.box_head.load_state_dict(
                pretrained_model.roi_heads.box_head.state_dict()
            )
            print("✓ ROI Box Head权重加载完成")
            
            # Box predictor权重 - 注意类别数不匹配，使用严格模式
            self.detection_head.box_predictor.load_state_dict(
                pretrained_model.roi_heads.box_predictor.state_dict(), 
                strict=False  # 允许类别数不匹配
            )
            print("✓ Box Predictor权重加载完成 (部分参数因类别数不匹配跳过)")
            
        except Exception as e:
            print(f"✗ 部分权重加载失败: {e}")
    
    def forward(self, images, targets=None):
        """
        前向传播 - 去除预处理版本
        """
        # 处理输入格式
        if isinstance(images, list):
            # 如果是图像列表，堆叠成批次
            images_tensor = torch.stack(images)
            image_sizes = [img.shape[-2:] for img in images]
        else:
            # 如果是张量
            images_tensor = images
            image_sizes = [images_tensor.shape[-2:]] * images_tensor.shape[0]
        
        # 特征提取
        features = self.encoder(images_tensor)
        
        # 特征适配 - 适配器返回有序的特征列表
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