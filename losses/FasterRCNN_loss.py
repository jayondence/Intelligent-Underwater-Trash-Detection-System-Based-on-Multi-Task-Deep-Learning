import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import RoIAlign, MultiScaleRoIAlign
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.transform import GeneralizedRCNNTransform
import torchvision.ops as ops

class DetectionLoss(nn.Module):
    """
    优化的检测损失函数
    结合Focal Loss和GIoU Loss
    """
    def __init__(self, alpha=0.25, gamma=2.0, giou_weight=1.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.giou_weight = giou_weight
        
    def focal_loss(self, inputs, targets):
        """Focal Loss用于分类"""
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return focal_loss.mean()
    
    def giou_loss(self, pred_boxes, target_boxes):
        """GIoU Loss用于边界框回归"""
        return ops.generalized_box_iou_loss(pred_boxes, target_boxes)
    
    def forward(self, class_logits, box_regression, labels, regression_targets):
        """计算总损失"""
        # 分类损失
        class_loss = self.focal_loss(class_logits, labels)
        
        # 回归损失
        reg_loss = self.giou_loss(box_regression, regression_targets)
        
        # 总损失
        total_loss = class_loss + self.giou_weight * reg_loss
        
        return {
            'loss_classifier': class_loss,
            'loss_box_reg': reg_loss,
            'total_loss': total_loss
        }