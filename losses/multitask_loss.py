"""水下垃圾检测的多任务损失函数 - 带样本平衡机制"""

from typing import List, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class FocalLoss(nn.Module):
    """Focal Loss - 专门处理样本不平衡问题"""
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        """
        参数:
            inputs: 预测logits [B, C, H, W]
            targets: 目标值 [B, C, H, W]
        """
        # 计算二元交叉熵
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        
        # 计算概率
        pt = torch.exp(-BCE_loss)  # pt = p if y=1, 1-p otherwise
        
        # Focal Loss计算
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class UnderwaterMultiTaskLoss(nn.Module):
    """水下垃圾检测多任务损失 - 带协同学习和样本平衡"""
    
    def __init__(self, cfg: Dict[str, Any] = None):
        super().__init__()
        
        if cfg is None:
            cfg = {}
        
        multitask_cfg = cfg.get('multitask', {})
        
        # 损失权重配置
        self.lambda_det = multitask_cfg.get('det_loss_weight', 1.0)
        self.lambda_enh = multitask_cfg.get('enh_loss_weight', 0.3)
        self.lambda_consistency = multitask_cfg.get('consistency_weight', 0.05)
        
        # 增强任务配置
        self.enh_mode = multitask_cfg.get('enh_mode', 'underwater_color')
        self.enh_loss_type = multitask_cfg.get('enh_loss_type', 'mse')
        
        # 初始化损失函数
        self.det_criterion = FocalLoss(alpha=0.25, gamma=2.0)  # 使用Focal Loss
        
        if self.enh_loss_type == 'mse':
            self.enh_criterion = nn.MSELoss()
        elif self.enh_loss_type == 'l1':
            self.enh_criterion = nn.L1Loss()
        else:
            self.enh_criterion = nn.MSELoss()
            
        # 特征一致性损失
        self.consistency_criterion = nn.MSELoss()
    
    def _create_gaussian_heatmap(self, center_x, center_y, sigma_x, sigma_y, H, W, device):
        """创建高斯热图 - 修正版本"""
        try:
            # 生成坐标网格
            y_grid, x_grid = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32), 
                indexing='ij'
            )
            
            # 计算高斯分布
            gaussian = torch.exp(
                -((x_grid - center_x) ** 2 / (2 * sigma_x ** 2 + 1e-8) + 
                (y_grid - center_y) ** 2 / (2 * sigma_y ** 2 + 1e-8))
            )
            
            return gaussian
        except Exception as e:
            print(f"Warning: Error creating gaussian heatmap: {e}")
            return torch.zeros(H, W, device=device)
    
    def _create_balanced_detection_target(self, targets, H, W, device):
        """创建平衡的检测目标 - 使用高斯热图代替单点标注"""
        B = len(targets)
        obj_t = torch.zeros((B, 1, H, W), device=device)
        
        for b in range(B):
            boxes = targets[b].get('boxes', None)
            
            # 修正：正确判断boxes是否为空
            if boxes is None:
                continue
                
            # 处理不同格式的boxes
            if isinstance(boxes, torch.Tensor):
                if boxes.numel() == 0:  # 空张量
                    continue
                boxes_np = boxes.cpu().numpy()
            else:
                if len(boxes) == 0:  # 空列表
                    continue
                boxes_np = boxes
                
            # 处理每个边界框
            for box in boxes_np:
                # 确保box是正确格式
                if len(box) < 4:
                    continue
                    
                x1, y1, x2, y2 = box[:4]  # 只取前4个值
                
                # 转换为特征图坐标
                fx1, fy1 = max(0, int(x1 * W)), max(0, int(y1 * H))
                fx2, fy2 = min(W-1, int(x2 * W)), min(H-1, int(y2 * H))
                
                if fx2 > fx1 and fy2 > fy1:
                    # 计算边界框中心
                    center_x, center_y = (fx1 + fx2) / 2, (fy1 + fy2) / 2
                    
                    # 基于目标尺寸计算高斯分布参数
                    bbox_width = fx2 - fx1
                    bbox_height = fy2 - fy1
                    sigma_x = max(bbox_width / 4, 2.0)
                    sigma_y = max(bbox_height / 4, 2.0)
                    
                    # 生成高斯热图
                    gaussian_heatmap = self._create_gaussian_heatmap(
                        center_x, center_y, sigma_x, sigma_y, H, W, device
                    )
                    
                    # 合并多个目标的热图
                    obj_t[b, 0] = torch.maximum(obj_t[b, 0], gaussian_heatmap)
        
        return obj_t
    
    def _create_underwater_enhancement_target(self, original_img, mode='underwater_color'):
        """创建水下图像增强目标"""
        B, C, H, W = original_img.shape
        
        if mode == 'underwater_color':
            # 颜色校正：减少蓝绿色偏，增强红色通道
            corrected = original_img.clone()
            if C == 3:  # RGB图像
                corrected[:, 2, :, :] = corrected[:, 2, :, :] * 1.2  # 增强红色
                corrected[:, 0, :, :] = corrected[:, 0, :, :] * 0.9  # 减弱蓝色
            return torch.clamp(corrected, 0, 1)
            
        elif mode == 'underwater_contrast': 
            # 对比度增强：提升目标可见性
            mean_val = original_img.mean(dim=[2, 3], keepdim=True)
            enhanced = (original_img - mean_val) * 1.3 + mean_val
            return torch.clamp(enhanced, 0, 1)
            
        elif mode == 'underwater_sharpen':
            # 边缘锐化：突出垃圾轮廓
            kernel = torch.tensor([[[[-1, -1, -1],
                                   [-1,  9, -1], 
                                   [-1, -1, -1]]]], dtype=torch.float32)
            kernel = kernel.repeat(C, 1, 1, 1).to(original_img.device)
            sharpened = F.conv2d(original_img, kernel, padding=1, groups=C)
            return torch.clamp(sharpened, 0, 1)
            
        else:
            # 默认返回颜色校正
            return self._create_underwater_enhancement_target(original_img, 'underwater_color')
    
    def _feature_consistency_loss(self, original_features, enhanced_features):
        """特征一致性损失：确保增强不破坏语义信息"""
        if original_features is None or enhanced_features is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
            
        consistency_loss = 0
        num_layers = 0
        
        for orig_feat, enh_feat in zip(original_features, enhanced_features):
            if orig_feat is not None and enh_feat is not None and orig_feat.shape == enh_feat.shape:
                # 计算特征图之间的相似度
                layer_loss = self.consistency_criterion(orig_feat, enh_feat)
                consistency_loss += layer_loss
                num_layers += 1
        
        return consistency_loss / max(num_layers, 1)
    
    def forward(self, obj_logits: torch.Tensor, box_reg: torch.Tensor, 
               enh_pred: torch.Tensor, targets: List[dict], images: torch.Tensor = None,
               original_features: List[torch.Tensor] = None, enhanced_features: List[torch.Tensor] = None):
        """
        多任务损失前向传播
        
        参数:
            obj_logits: 物体性预测 [B, 1, H, W]
            box_reg: 边界框回归 [B, 4, H, W] 
            enh_pred: 增强图像预测 [B, 3, H, W]
            targets: 目标标注列表
            images: 原始输入图像 [B, 3, H, W]
            original_features: 原始图像特征列表
            enhanced_features: 增强图像特征列表
            
        返回:
            total_loss: 总损失
            logs: 各损失分量日志
        """
        B, _, H, W = obj_logits.shape
        device = obj_logits.device
        
        # === 1. 检测损失计算 ===
        # 使用高斯热图目标解决样本不平衡
        obj_t = self._create_balanced_detection_target(targets, H, W, device)
        det_loss = self.det_criterion(obj_logits, obj_t)
        
        # === 2. 增强损失计算 ===
        enh_t_list = []
        for b in range(B):
            t = targets[b].get('enh_image', None)
            
            if t is None and images is not None:
                # 自动生成水下增强目标
                original_img = images[b].unsqueeze(0)
                t = self._create_underwater_enhancement_target(original_img, self.enh_mode)
                t = t.squeeze(0)
            elif t is None:
                # 回退处理
                t = torch.zeros_like(enh_pred[b])
            
            enh_t_list.append(t.to(device) if isinstance(t, torch.Tensor) 
                            else torch.tensor(t, dtype=torch.float32, device=device))
                    
        enh_target = torch.stack(enh_t_list, dim=0)
        
        # 尺寸对齐
        if enh_target.shape[2:] != enh_pred.shape[2:]:
            enh_target = F.interpolate(enh_target, size=enh_pred.shape[2:], 
                                     mode='bilinear', align_corners=False)
                
        enh_loss = self.enh_criterion(enh_pred, enh_target)
        
        # === 3. 特征一致性损失 ===
        consistency_loss = self._feature_consistency_loss(original_features, enhanced_features)
        
        # === 4. 总损失计算 ===
        total_loss = (self.lambda_det * det_loss + 
                     self.lambda_enh * enh_loss + 
                     self.lambda_consistency * consistency_loss)
        
        # 损失日志记录
        logs = {
            'detection': round(float(det_loss.item()), 6), 
            'enhancement': round(float(enh_loss.item()), 6), 
            'consistency': round(float(consistency_loss.item()), 6),
            'total': round(float(total_loss.item()), 6)
        }
        
        return total_loss, logs

# 保持向后兼容
MultiTaskLoss = UnderwaterMultiTaskLoss

__all__ = ["UnderwaterMultiTaskLoss", "MultiTaskLoss", "FocalLoss"]