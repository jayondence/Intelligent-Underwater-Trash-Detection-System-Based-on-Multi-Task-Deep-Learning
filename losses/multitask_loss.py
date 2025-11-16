# losses/multitask_loss.py
"""水下垃圾检测的多任务损失函数 - 稳定版本"""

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

class UnderwaterMultiTaskLoss(nn.Module):
    """稳定的多任务损失函数"""
    
    def __init__(self, cfg: Dict[str, Any] = None):
        super().__init__()
        
        if cfg is None:
            cfg = {}
        
        multitask_cfg = cfg.get('multitask', {})
        
        # 🎯 损失权重配置
        self.lambda_det = multitask_cfg.get('det_loss_weight', 1.0)
        self.lambda_enh = multitask_cfg.get('enh_loss_weight', 0.3)
        self.lambda_consistency = multitask_cfg.get('consistency_weight', 0.05)
        
        # 🎯 初始化损失函数
        self.det_criterion = FocalLoss(alpha=0.25, gamma=2.0)
        
        # 🎯 简化：只使用MSE损失确保稳定性
        self.enh_criterion = nn.MSELoss()
        self.consistency_criterion = nn.MSELoss()

    def forward(self, obj_logits: List[torch.Tensor], box_reg: torch.Tensor, 
               enh_pred: torch.Tensor, targets: List[dict], images: torch.Tensor = None,
               original_features: List[torch.Tensor] = None, enhanced_features: List[torch.Tensor] = None):
        """
        🎯 稳定的前向传播 - 保持接口完全兼容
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
        
        # === 1. 检测损失计算 ===
        det_loss = self._compute_detection_loss(obj_logits, targets, device)
        
        # === 2. 增强损失计算 ===
        # 🎯 关键修改：始终使用监督损失，确保训练稳定
        enh_loss = self._compute_supervised_enhancement_loss(enh_pred, targets, device)
        
        # === 3. 特征一致性损失 ===
        consistency_loss = self._compute_consistency_loss(original_features, enhanced_features, device)
        
        # === 4. 总损失计算 ===
        total_loss = (self.lambda_det * det_loss + 
                     self.lambda_enh * enh_loss + 
                     self.lambda_consistency * consistency_loss)
        
        # 🎯 损失日志记录
        logs = {
            'detection': round(float(det_loss.item()), 6), 
            'enhancement': round(float(enh_loss.item()), 6), 
            'consistency': round(float(consistency_loss.item()), 6),
            'total': round(float(total_loss.item()), 6)
        }
        
        return total_loss, logs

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

__all__ = ["UnderwaterMultiTaskLoss", "MultiTaskLoss", "FocalLoss"]