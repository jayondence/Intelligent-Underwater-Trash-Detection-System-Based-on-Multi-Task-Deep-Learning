import torch
import torch.nn as nn
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead

class FasterRCNNHead(nn.Module):
    """
    适配多任务架构的Faster R-CNN检测头
    直接从ResNet特征工作，不依赖图像预处理
    """
    def __init__(self, num_classes=81, in_channels=256):
        super().__init__()
        
        self.featmap_names = ['c2', 'c3', 'c4']
        num_feature_maps = len(self.featmap_names)
        
        # 使用官方Faster R-CNN的锚框配置（针对3个特征图）
        anchor_sizes = ((32,), (64,), (128,), (256,), (512,))
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
        
        # 但需要确保特征图数量与锚框配置匹配
        # 如果特征图少于锚框配置，截取前几个
        if num_feature_maps < len(anchor_sizes):
            anchor_sizes = anchor_sizes[:num_feature_maps]
            aspect_ratios = aspect_ratios[:num_feature_maps]
        
        rpn_anchor_generator = AnchorGenerator(anchor_sizes, aspect_ratios)
        rpn_head = RPNHead(in_channels, rpn_anchor_generator.num_anchors_per_location()[0])
        
        # RPN参数
        self.rpn = RegionProposalNetwork(
            anchor_generator=rpn_anchor_generator,
            head=rpn_head,
            fg_iou_thresh=0.7,
            bg_iou_thresh=0.3,
            batch_size_per_image=256,
            positive_fraction=0.5,
            pre_nms_top_n={"training": 2000, "testing": 1000},
            post_nms_top_n={"training": 2000, "testing": 1000},
            nms_thresh=0.7
        )
        
        # ROI Align - 适配ResNet特征尺度
        self.roi_align = MultiScaleRoIAlign(
            featmap_names=self.featmap_names,
            output_size=7,
            sampling_ratio=2
        )
        
        # ROI Heads
        self.box_head = TwoMLPHead(in_channels * 7 * 7, 1024)
        self.box_predictor = FastRCNNPredictor(1024, num_classes)
        
        # ROI Heads参数
        self.roi_heads = RoIHeads(
            box_roi_pool=self.roi_align,
            box_head=self.box_head,
            box_predictor=self.box_predictor,
            fg_iou_thresh=0.5,
            bg_iou_thresh=0.5,
            batch_size_per_image=512,
            positive_fraction=0.25,
            bbox_reg_weights=None,
            score_thresh=0.05,
            nms_thresh=0.5,
            detections_per_img=100
        )
    
    def forward(self, features, image_sizes, targets=None):
        """
        前向传播 - 修复版本
        """
        # 创建ImageList对象 - RPN需要这个
        from torchvision.models.detection.image_list import ImageList
        
        # 假设所有图像尺寸相同
        if isinstance(features, dict):
            first_feature = next(iter(features.values()))
        else:
            first_feature = features[0]
        
        batch_size = first_feature.shape[0]
        h, w = first_feature.shape[-2:]
        estimated_image_size = (h * 32, w * 32)  # 估计原始图像尺寸
        image_sizes = [estimated_image_size] * batch_size
        
        # 创建ImageList对象
        dummy_images = torch.randn(batch_size, 3, *estimated_image_size, device=first_feature.device)
        images = ImageList(dummy_images, image_sizes)
        
        # 确保features是字典格式
        if isinstance(features, list):
            features_dict = {
                '0': features[0],  # ROI Heads也期望数字键名
                '1': features[1],
                '2': features[2]
            }
            features = features_dict
        
        # RPN前向传播
        if self.training:
            if targets is None:
                raise ValueError("训练模式下需要提供targets")
            proposals, proposal_losses = self.rpn(images, features, targets)
            
            # ROI Heads前向传播 - 正确的参数顺序
            detector_losses = self.roi_heads(features, proposals, image_sizes, targets)
            losses = {**detector_losses, **proposal_losses}
            return losses
        else:
            proposals, _ = self.rpn(images, features, None)
            
            # ROI Heads前向传播 - 正确的参数顺序
            detections = self.roi_heads(features, proposals, image_sizes, None)
            return detections