# losses/multitask_loss.py
"""水下垃圾检测的多任务损失函数 - 适配三元组检测头"""

from typing import List, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """Focal Loss - 专门处理样本不平衡问题"""
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class ClassificationLoss(nn.Module):
    """分类损失函数"""
    
    def __init__(self, num_classes=22, reduction='mean'):
        super().__init__()
        self.num_classes = num_classes
        self.reduction = reduction
        self.criterion = nn.CrossEntropyLoss(reduction=reduction)
        
    def forward(self, inputs, targets):
        B, C, H, W = inputs.shape
        
        # 将输入和目标重新形状
        inputs_flat = inputs.permute(0, 2, 3, 1).contiguous().view(-1, C)
        targets_flat = targets.squeeze(1).view(-1).long()
        
        # 只计算有目标的位置
        valid_mask = targets_flat > 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=inputs.device)
            
        valid_inputs = inputs_flat[valid_mask]
        valid_targets = targets_flat[valid_mask] - 1
        
        return self.criterion(valid_inputs, valid_targets)

class UnderwaterMultiTaskLoss(nn.Module):
    """稳定的多任务损失函数 - 完善配置读取"""
    
    def __init__(self, cfg: Dict[str, Any] = None):
        super().__init__()
        
        if cfg is None:
            cfg = {}
        
        # 🎯 正确读取配置层级
        model_cfg = cfg.get('model', {})
        multitask_cfg = model_cfg.get('multitask', {})
        
        # 🎯 从配置读取所有损失权重
        self.lambda_det = multitask_cfg.get('det_loss_weight', 1.0)
        self.lambda_cls = multitask_cfg.get('cls_loss_weight', 0.5)
        self.lambda_enh = multitask_cfg.get('enh_loss_weight', 0.3)
        self.lambda_consistency = multitask_cfg.get('consistency_weight', 0.05)
        
        # 🎯 从配置读取类别数
        num_classes = model_cfg.get('num_classes', 22)
        
        # 初始化损失函数
        self.det_criterion = FocalLoss(alpha=0.25, gamma=2.0)
        self.cls_criterion = ClassificationLoss(num_classes=num_classes)  # 🎯 使用配置的类别数
        self.enh_criterion = nn.MSELoss()
        self.consistency_criterion = nn.MSELoss()
        
        print(f"🎯 损失权重配置 - 检测: {self.lambda_det}, 分类: {self.lambda_cls}, "
              f"增强: {self.lambda_enh}, 一致性: {self.lambda_consistency}")

    def forward(self, obj_logits: List[torch.Tensor], box_reg: torch.Tensor, 
               enh_pred: torch.Tensor, targets: List[dict], images: torch.Tensor = None,
               original_features: List[torch.Tensor] = None, enhanced_features: List[torch.Tensor] = None,
               cls_logits: List[torch.Tensor] = None):
        """
        🎯 适配三元组检测头的前向传播
        """
        # 设备处理
        if isinstance(obj_logits, list) and len(obj_logits) > 0:
            device = obj_logits[0].device
        elif obj_logits is not None:
            device = obj_logits.device
        else:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 兼容性处理
        if not isinstance(obj_logits, list):
            obj_logits = [obj_logits]
        if cls_logits is not None and not isinstance(cls_logits, list):
            cls_logits = [cls_logits]
        
        # === 损失计算 ===
        det_loss = self._compute_detection_loss(obj_logits, targets, device)
        cls_loss = self._compute_classification_loss(cls_logits, targets, device)
        enh_loss = self._compute_supervised_enhancement_loss(enh_pred, targets, device)
        consistency_loss = self._compute_consistency_loss(original_features, enhanced_features, device)
        
        # === 总损失计算 - 使用配置的权重 ===
        total_loss = (self.lambda_det * det_loss + 
                     self.lambda_cls * cls_loss +
                     self.lambda_enh * enh_loss + 
                     self.lambda_consistency * consistency_loss)
        
        # 🎯 损失日志记录
        logs = {
            'detection': round(float(det_loss.item()), 6), 
            'classification': round(float(cls_loss.item()), 6),
            'enhancement': round(float(enh_loss.item()), 6), 
            'consistency': round(float(consistency_loss.item()), 6),
            'total': round(float(total_loss.item()), 6)
        }
        
        return total_loss, logs

    def _compute_classification_loss(self, cls_logits, targets, device):
        """计算分类损失"""
        if cls_logits is None or len(cls_logits) == 0:
            return torch.tensor(0.0, device=device)
        
        # 创建分类目标
        cls_targets = self._create_classification_targets(targets, [logit.shape for logit in cls_logits], device)
        
        cls_loss = 0
        num_scales = 0
        
        for output, target in zip(cls_logits, cls_targets):
            if output is not None and target is not None:
                scale_loss = self.cls_criterion(output, target)
                cls_loss += scale_loss
                num_scales += 1
        
        return cls_loss / max(num_scales, 1)

    def _create_classification_targets(self, targets, feature_shapes, device):
        """为多尺度分类创建目标"""
        cls_targets = []
        
        for i, feat_shape in enumerate(feature_shapes):
            B, num_classes, H, W = feat_shape
            # 创建分类目标，0表示背景，1~num_classes-1表示具体类别
            cls_t = torch.zeros((B, 1, H, W), device=device, dtype=torch.long)
            
            for b in range(B):
                boxes = targets[b].get('boxes', None)
                labels = targets[b].get('labels', None)
                
                if boxes is None or len(boxes) == 0 or labels is None:
                    continue
                    
                for box, label in zip(boxes, labels):
                    if len(box) < 4:
                        continue
                        
                    x1, y1, x2, y2 = box[:4]
                    fx1, fy1 = max(0, int(x1 * W)), max(0, int(y1 * H))
                    fx2, fy2 = min(W-1, int(x2 * W)), min(H-1, int(y2 * H))
                    
                    if fx2 > fx1 and fy2 > fy1:
                        # 将类别标签填充到边界框区域
                        cls_t[b, 0, fy1:fy2, fx1:fx2] = label.long()
            
            cls_targets.append(cls_t)
        
        return cls_targets

    def _compute_supervised_enhancement_loss(self, enh_pred, targets, device):
        """监督增强损失计算 - 使用数据加载器提供的增强目标"""
        if enh_pred is None:
            return torch.tensor(0.0, device=device)
        
        B = enh_pred.shape[0]
        enh_t_list = []
        
        for b in range(B):
            # 🎯 关键：使用数据加载器生成的增强目标
            t = targets[b].get('enh_image', None)
            
            if t is None:
                # 创建默认目标（应该不会发生，因为数据加载器总是提供enh_image）
                t = torch.zeros_like(enh_pred[b])
            
            enh_t_list.append(t.to(device))
        
        enh_target = torch.stack(enh_t_list, dim=0)
        
        # 尺寸对齐
        if enh_target.shape[2:] != enh_pred.shape[2:]:
            enh_target = F.interpolate(enh_target, size=enh_pred.shape[2:], 
                                     mode='bilinear', align_corners=False)
        
        return self.enh_criterion(enh_pred, enh_target)

    def _compute_detection_loss(self, det_outputs, targets, device):
        """计算多尺度检测损失"""
        if det_outputs is None or len(det_outputs) == 0:
            return torch.tensor(0.0, device=device)
        
        feature_shapes = [output.shape for output in det_outputs]
        det_targets = self._create_detection_targets(targets, feature_shapes, device)
        
        det_loss = 0
        num_scales = 0
        
        for output, target in zip(det_outputs, det_targets):
            if output is not None and target is not None:
                if output.shape[1] > 1:
                    obj_pred = output[:, :1, :, :]
                else:
                    obj_pred = output
                
                scale_loss = self.det_criterion(obj_pred, target)
                det_loss += scale_loss
                num_scales += 1
        
        return det_loss / max(num_scales, 1)
    
    def _create_detection_targets(self, targets, feature_shapes, device):
        """为多尺度检测创建目标"""
        det_targets = []
        
        for i, feat_shape in enumerate(feature_shapes):
            B, _, H, W = feat_shape
            obj_t = torch.zeros((B, 1, H, W), device=device)
            
            for b in range(B):
                boxes = targets[b].get('boxes', None)
                if boxes is None or len(boxes) == 0:
                    continue
                    
                for box in boxes:
                    if len(box) < 4:
                        continue
                        
                    x1, y1, x2, y2 = box[:4]
                    fx1, fy1 = max(0, int(x1 * W)), max(0, int(y1 * H))
                    fx2, fy2 = min(W-1, int(x2 * W)), min(H-1, int(y2 * H))
                    
                    if fx2 > fx1 and fy2 > fy1:
                        obj_t[b, 0, fy1:fy2, fx1:fx2] = 1.0
            
            det_targets.append(obj_t)
        
        return det_targets
    
    def _compute_consistency_loss(self, original_features, enhanced_features, device):
        """计算特征一致性损失"""
        if original_features is None or enhanced_features is None:
            return torch.tensor(0.0, device=device)
        
        consistency_loss = 0
        num_layers = 0
        
        for orig_feat, enh_feat in zip(original_features, enhanced_features):
            if (orig_feat is not None and enh_feat is not None and 
                orig_feat.shape == enh_feat.shape):
                layer_loss = self.consistency_criterion(orig_feat, enh_feat)
                consistency_loss += layer_loss
                num_layers += 1
        
        if num_layers == 0:
            return torch.tensor(0.0, device=device)
        
        return consistency_loss / num_layers

# 保持向后兼容
MultiTaskLoss = UnderwaterMultiTaskLoss

__all__ = ["UnderwaterMultiTaskLoss", "MultiTaskLoss", "FocalLoss", "ClassificationLoss"]