"""Training engine for multi-task model with visualization support."""

import time
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
import matplotlib.pyplot as plt


class Trainer:
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                criterion, device: torch.device = torch.device('cpu'), 
                log_interval: int = 100, save_dir: str = 'checkpoints', scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.log_interval = log_interval
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.scheduler = scheduler  # 🎯 保存调度器
        
        # 更新：添加一致性损失记录
        self.history = {
            'train_total_loss': [], 'train_det_loss': [], 'train_enh_loss': [], 'train_consistency_loss': [],
            'val_total_loss': [], 'val_det_loss': [], 'val_enh_loss': [], 'val_consistency_loss': [],
            'learning_rates': []  # 🎯 记录学习率变化
        }
    
    def train_epoch(self, dataloader, epoch: int, log_interval) -> Dict[str, Any]:
        self.model.train()
        running_total, running_det, running_enh, running_consistency = 0.0, 0.0, 0.0, 0.0
        start_time = time.time()
        
        for i, (imgs, det_targets, enh_targets) in enumerate(dataloader):
            imgs = imgs.to(self.device)
            batch_targets = []
            for b in range(len(det_targets)):
                t = det_targets[b]
                t2 = {
                    'boxes': t['boxes'].to(self.device), 
                    'labels': t['labels'].to(self.device), 
                    'enh_image': enh_targets[b].to(self.device)
                }
                batch_targets.append(t2)

            self.optimizer.zero_grad()
            outputs = self.model(imgs, training_mode=True)
            
            # 修正：使用正确的输出键名
            obj_logits = outputs['obj_logits']
            cls_logits = outputs.get('cls_logits', [None])
            box_reg = outputs['box_reg']
            enhanced_img = outputs['enhanced_img']
            original_features = outputs.get('original_features')
            enhanced_features = outputs.get('enhanced_features')

            # 修正：传入所有参数，包括特征
            loss, logs = self.criterion(
                obj_logits, 
                box_reg, 
                enhanced_img, 
                batch_targets, 
                images=imgs,
                original_features=original_features,
                enhanced_features=enhanced_features,
                cls_logits=cls_logits
            )
            loss.backward()
            self.optimizer.step()
            
            # 累积各种损失
            running_total += logs.get('total', loss.item())
            running_det += logs.get('detection', 0.0)
            running_enh += logs.get('enhancement', 0.0)
            running_consistency += logs.get('consistency', 0.0)
            
            if (i + 1) % log_interval == 0:
                elapsed = time.time() - start_time
                avg_total = running_total / (i + 1)
                avg_det = running_det / (i + 1)
                avg_enh = running_enh / (i + 1)
                avg_consistency = running_consistency / (i + 1)
                
                # 🎯 显示当前学习率
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch} Iter {i+1}/{len(dataloader)} - "
                    f"Total: {avg_total:.4f} | Det: {avg_det:.4f} | "
                    f"Enh: {avg_enh:.4f} | Cons: {avg_consistency:.4f} | "
                    f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s")

        # 记录epoch平均损失
        epoch_total = running_total / len(dataloader)
        epoch_det = running_det / len(dataloader)
        epoch_enh = running_enh / len(dataloader)
        epoch_consistency = running_consistency / len(dataloader)
        
        self.history['train_total_loss'].append(epoch_total)
        self.history['train_det_loss'].append(epoch_det)
        self.history['train_enh_loss'].append(epoch_enh)
        self.history['train_consistency_loss'].append(epoch_consistency)
        
        # 🎯 记录学习率
        current_lr = self.optimizer.param_groups[0]['lr']
        self.history['learning_rates'].append(current_lr)
        
        return {
            'epoch_total_loss': round(float(epoch_total), 6),
            'epoch_det_loss': round(float(epoch_det), 6), 
            'epoch_enh_loss': round(float(epoch_enh), 6),
            'epoch_consistency_loss': round(float(epoch_consistency), 6),
            'learning_rate': round(float(current_lr), 8)  # 🎯 返回学习率
        }
    
    def validate_epoch(self, val_dataloader, epoch: int):
        """验证epoch"""
        self.model.eval()
        running_total, running_det, running_enh, running_consistency = 0.0, 0.0, 0.0, 0.0
        
        with torch.no_grad():
            for imgs, det_targets, enh_targets in val_dataloader:
                imgs = imgs.to(self.device)
                batch_targets = []
                for b in range(len(det_targets)):
                    t = det_targets[b]
                    t2 = {
                        'boxes': t['boxes'].to(self.device),
                        'labels': t['labels'].to(self.device),
                        'enh_image': enh_targets[b].to(self.device)
                    }
                    batch_targets.append(t2)
                
                outputs = self.model(imgs, training_mode=True)
                
                # 修正：使用正确的输出键名
                obj_logits = outputs['obj_logits']
                cls_logits = outputs.get('cls_logits', [None])  # 适配可能没有cls_logits的情况
                box_reg = outputs['box_reg']
                enhanced_img = outputs['enhanced_img']
                original_features = outputs.get('original_features')
                enhanced_features = outputs.get('enhanced_features')
                
                loss, logs = self.criterion(
                    obj_logits, 
                    box_reg, 
                    enhanced_img, 
                    batch_targets,
                    images=imgs,
                    original_features=original_features,
                    enhanced_features=enhanced_features,
                    cls_logits=cls_logits  # 新增参数
                )
                
                running_total += logs.get('total', loss.item())
                running_det += logs.get('detection', 0.0)
                running_enh += logs.get('enhancement', 0.0)
                running_consistency += logs.get('consistency', 0.0)
        
        epoch_total = running_total / len(val_dataloader)
        epoch_det = running_det / len(val_dataloader)
        epoch_enh = running_enh / len(val_dataloader)
        epoch_consistency = running_consistency / len(val_dataloader)
        
        self.history['val_total_loss'].append(epoch_total)
        self.history['val_det_loss'].append(epoch_det)
        self.history['val_enh_loss'].append(epoch_enh)
        self.history['val_consistency_loss'].append(epoch_consistency)
        
        return {
            'val_total_loss': round(float(epoch_total), 6),
            'val_det_loss': round(float(epoch_det), 6),
            'val_enh_loss': round(float(epoch_enh), 6),
            'val_consistency_loss': round(float(epoch_consistency), 6)
        }
    
    def plot_training_curves(self, save_path: str = None):
        """绘制训练曲线"""
        if save_path is None:
            save_path = "pics/visualization/training_curves.png"
        
        epochs = range(1, len(self.history['train_total_loss']) + 1)
        
        plt.figure(figsize=(20, 5))
        
        # 子图1: 总损失
        plt.subplot(1, 4, 1)
        plt.plot(epochs, self.history['train_total_loss'], 'b-', label='Train Total', linewidth=2)
        if self.history['val_total_loss']:
            plt.plot(epochs, self.history['val_total_loss'], 'r-', label='Val Total', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Total Loss'); plt.title('Total Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图2: 检测损失
        plt.subplot(1, 4, 2)
        plt.plot(epochs, self.history['train_det_loss'], 'g-', label='Train Det', linewidth=2)
        if self.history['val_det_loss']:
            plt.plot(epochs, self.history['val_det_loss'], 'orange', label='Val Det', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Detection Loss'); plt.title('Detection Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图3: 增强损失
        plt.subplot(1, 4, 3)
        plt.plot(epochs, self.history['train_enh_loss'], 'purple', label='Train Enh', linewidth=2)
        if self.history['val_enh_loss']:
            plt.plot(epochs, self.history['val_enh_loss'], 'brown', label='Val Enh', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Enhancement Loss'); plt.title('Enhancement Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图4: 一致性损失
        plt.subplot(1, 4, 4)
        plt.plot(epochs, self.history['train_consistency_loss'], 'teal', label='Train Cons', linewidth=2)
        if self.history['val_consistency_loss']:
            plt.plot(epochs, self.history['val_consistency_loss'], 'coral', label='Val Cons', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Consistency Loss'); plt.title('Consistency Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"训练曲线已保存到: {save_path}")
