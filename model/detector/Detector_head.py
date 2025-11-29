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
    def __init__(self, num_classes=81, in_channels=256,detector_cfg=None):
        super().__init__()
        self.featmap_names = ['c2', 'c3', 'c4']
        num_feature_maps = len(self.featmap_names)
        self.detector_cfg = detector_cfg or {}
        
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
        
        detector_cfg = self.detector_cfg
        rpn_cfg = detector_cfg.get('rpn', {})
        roi_cfg = detector_cfg.get('roi', {})
        
        # 从配置加载RPN参数
        self.rpn = RegionProposalNetwork(
            anchor_generator=rpn_anchor_generator,
            head=rpn_head,
            fg_iou_thresh=rpn_cfg.get('fg_iou_thresh', 0.7),
            bg_iou_thresh=rpn_cfg.get('bg_iou_thresh', 0.3),
            batch_size_per_image=rpn_cfg.get('batch_size_per_image', 256),
            positive_fraction=rpn_cfg.get('positive_fraction', 0.5),
            pre_nms_top_n=rpn_cfg.get('pre_nms_top_n', {"training": 2000, "testing": 1000}),
            post_nms_top_n=rpn_cfg.get('post_nms_top_n', {"training": 2000, "testing": 1000}),
            nms_thresh=rpn_cfg.get('nms_thresh', 0.7)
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
            fg_iou_thresh=roi_cfg.get('fg_iou_thresh', 0.5),
            bg_iou_thresh=roi_cfg.get('bg_iou_thresh', 0.5),
            batch_size_per_image=roi_cfg.get('batch_size_per_image', 512),
            positive_fraction=roi_cfg.get('positive_fraction', 0.25),
            bbox_reg_weights=None,
            score_thresh=roi_cfg.get('score_thresh', 0.01),
            nms_thresh=roi_cfg.get('nms_thresh', 0.5),
            detections_per_img=roi_cfg.get('detections_per_img', 100)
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
        
        # 确保features是字典格式，且键名正确
        if isinstance(features, list):
            # 如果是列表，转换成正确的字典格式
            features_dict = {
                'c2': features[0],  # 小尺度特征
                'c3': features[1],  # 中尺度特征
                'c4': features[2]   # 大尺度特征
            }
            features = features_dict
        elif isinstance(features, dict) and '0' in features:
            # 如果已经是数字键名字典，转换成字母键名
            features_dict = {
                'c2': features['0'],
                'c3': features['1'], 
                'c4': features['2']
            }
            features = features_dict
        # 如果已经是 {'c2','c3','c4'} 格式，保持不变
        
        # RPN前向传播
        if self.training:
            if targets is None:
                raise ValueError("训练模式下需要提供targets")
            
            # RPN前向传播
            rpn_output = self.rpn(images, features, targets)
            
            # 处理RPN返回格式
            if isinstance(rpn_output, tuple):
                # rpn 返回 (proposals, loss_dict)
                proposals, proposal_losses = rpn_output
            else:
                # 如果直接返回其他格式，需要适配
                proposals = rpn_output
                proposal_losses = {}
            
            # ROI Heads前向传播
            roi_output = self.roi_heads(features, proposals, image_sizes, targets)
            
            # 处理ROI Heads返回格式
            if isinstance(roi_output, tuple):
                # roi_heads 返回 (loss_dict, detections)
                detector_losses = roi_output[0]
            elif isinstance(roi_output, dict):
                # 直接返回损失字典
                detector_losses = roi_output
            elif isinstance(roi_output, list):
                # 如果是列表，转换为字典
                detector_losses = {f'loss_{i}': loss for i, loss in enumerate(roi_output)}
            else:
                detector_losses = {}
            
            # 处理proposal_losses格式
            if isinstance(proposal_losses, tuple):
                # 如果是元组，取第二个元素（假设是损失字典）
                proposal_losses_dict = proposal_losses[1] if len(proposal_losses) > 1 else {}
            elif isinstance(proposal_losses, dict):
                proposal_losses_dict = proposal_losses
            elif isinstance(proposal_losses, list):
                proposal_losses_dict = {f'rpn_loss_{i}': loss for i, loss in enumerate(proposal_losses)}
            else:
                proposal_losses_dict = {}
            
            # 合并损失
            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses_dict)
            
            # 如果合并后还是空的，创建一个默认损失
            if not losses:
                losses = {'loss_default': torch.tensor(0.0, device=features.device)}
            
            return losses
        
        else:
            # 推理模式
            rpn_output = self.rpn(images, features, None)
            if isinstance(rpn_output, tuple):
                proposals, _ = rpn_output
            else:
                proposals = rpn_output
            
            roi_output = self.roi_heads(features, proposals, image_sizes, None)
            
            if isinstance(roi_output, tuple):
                detections = roi_output[0]  # 🔑 注意：roi_output的以一个元素是检测结果，第二个是损失字典（推理模式下返回空字典）！
            else:
                detections = roi_output
                
            return detections