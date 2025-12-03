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
        
        # 获取特征图以确定设备
        if isinstance(features, dict):
            first_feature = next(iter(features.values()))
        else:
            first_feature = features[0]
        
        batch_size = first_feature.shape[0]
        device = first_feature.device  # ✅ 获取设备
        
        # 🎯 使用传入的image_sizes（现在应该是真实尺寸）
        if image_sizes is None:
            # 后备方案：保守估计
            h, w = first_feature.shape[-2:]
            estimated_image_size = (h * 8, w * 8)  # 使用最小stride
            image_sizes = [estimated_image_size] * batch_size
        
        # 创建ImageList对象
        from torchvision.models.detection.image_list import ImageList
        
        # 使用正确的设备创建dummy图像
        dummy_images = torch.randn(batch_size, 3, *image_sizes[0], device=device)  # ✅ device已定义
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
            
            # 🔴 修正：根据源码，RPN返回 (boxes, losses_dict)
            # losses_dict 已经是字典格式，包含 loss_objectness 和 loss_rpn_box_reg
            if isinstance(rpn_output, tuple) and len(rpn_output) == 2:
                proposals, rpn_losses_dict = rpn_output
                # rpn_losses_dict 应该是字典：{"loss_objectness": tensor, "loss_rpn_box_reg": tensor}
            else:
                # 如果不是期望的格式，尝试处理
                proposals = rpn_output
                rpn_losses_dict = {}
            
            # ROI Heads前向传播
            roi_output = self.roi_heads(features, proposals, image_sizes, targets)
            
            # 🔴 修正：根据源码，ROI Heads返回 (detections, losses_dict)
            # 训练模式下：losses_dict 包含 loss_classifier 和 loss_box_reg
            if isinstance(roi_output, tuple) and len(roi_output) == 2:
                # roi_output[0] 是检测结果（训练时可能为空或占位符）
                # roi_output[1] 是损失字典
                roi_losses_dict = roi_output[1]
                # roi_losses_dict 应该是字典：{"loss_classifier": tensor, "loss_box_reg": tensor}
            else:
                # 如果不是期望的格式
                roi_losses_dict = {}
            
            # 🔴 关键：合并两个损失字典
            losses = {}
            
            # 首先添加RPN损失
            if isinstance(rpn_losses_dict, dict):
                # 确保这两个键都存在
                if "loss_objectness" in rpn_losses_dict:
                    losses["loss_objectness"] = rpn_losses_dict["loss_objectness"]
                else:
                    losses["loss_objectness"] = torch.tensor(0.0, device=first_feature.device)
                    
                if "loss_rpn_box_reg" in rpn_losses_dict:
                    losses["loss_rpn_box_reg"] = rpn_losses_dict["loss_rpn_box_reg"]
                else:
                    losses["loss_rpn_box_reg"] = torch.tensor(0.0, device=first_feature.device)
            else:
                # 如果不是字典，设置默认值
                losses["loss_objectness"] = torch.tensor(0.0, device=first_feature.device)
                losses["loss_rpn_box_reg"] = torch.tensor(0.0, device=first_feature.device)
            
            # 然后添加ROI Head损失
            if isinstance(roi_losses_dict, dict):
                # 确保这两个键都存在
                if "loss_classifier" in roi_losses_dict:
                    losses["loss_classifier"] = roi_losses_dict["loss_classifier"]
                else:
                    losses["loss_classifier"] = torch.tensor(0.0, device=first_feature.device)
                    
                if "loss_box_reg" in roi_losses_dict:
                    losses["loss_box_reg"] = roi_losses_dict["loss_box_reg"]
                else:
                    losses["loss_box_reg"] = torch.tensor(0.0, device=first_feature.device)
            else:
                # 如果不是字典，设置默认值
                losses["loss_classifier"] = torch.tensor(0.0, device=first_feature.device)
                losses["loss_box_reg"] = torch.tensor(0.0, device=first_feature.device)
            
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