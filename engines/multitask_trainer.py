# engines/multitask_trainer.py
import time
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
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
        self.scheduler = scheduler

        # 损失记录 - 增强FasterRCNN支持
        self.history = {
            'train_total_loss': [], 'train_det_loss': [], 'train_enh_loss': [], 
            'train_enh_pixel_loss': [], 'train_enh_perceptual_loss': [], 'train_consistency_loss': [],
            'train_det_classifier': [],'train_det_box_reg':[], 'train_det_objectness': [], 'train_det_rpn_box_reg': [],
            'val_total_loss': [], 'val_det_loss': [], 'val_enh_loss': [],
            'val_enh_pixel_loss': [], 'val_enh_perceptual_loss': [], 'val_consistency_loss': [],
            'val_det_classifier': [], 'val_det_box_reg': [], 'val_det_objectness': [], 'val_det_rpn_box_reg': [],
            'learning_rates': []
        }

    def _prepare_batch_targets(self, det_targets, enh_targets):
        """准备批次目标 - 适配FasterRCNN格式"""
        batch_targets = []
        for b in range(len(det_targets)):
            t = det_targets[b]
            # 保持FasterRCNN需要的格式
            target_dict = {
                'boxes': t['boxes'].to(self.device),
                'labels': t['labels'].to(self.device)
            }
            # 添加增强目标图像
            if enh_targets is not None and b < len(enh_targets):
                target_dict['enh_image'] = enh_targets[b].to(self.device)
                target_dict['original_image'] = enh_targets[b].to(self.device)  # 为增强损失提供目标
            batch_targets.append(target_dict)
        return batch_targets

    def _unpack_outputs(self, outputs: Dict[str, Any]) -> Tuple:
        """统一的输出解包方法 - 适配FasterRCNN"""
        # 检测输出 - 适配新接口
        if 'detections' in outputs:
            detection_outputs = outputs['detections']
        elif 'preds' in outputs:
            detection_outputs = outputs['preds']  # 向后兼容
        else:
            # 如果没有检测输出，创建空字典
            detection_outputs = {}
        
        # 增强输出
        enhanced_image = outputs.get('enhanced_img', None)
        if enhanced_image is None:
            raise KeyError("模型输出中未找到 'enhanced_img'")
        
        # 一致性特征（可选）
        original_features = outputs.get('original_features', None)
        enhanced_features = outputs.get('enhanced_features', None)
        
        return detection_outputs, enhanced_image, original_features, enhanced_features

    def train_epoch(self, dataloader, epoch: int, log_interval: int = 100) -> Dict[str, Any]:
        """训练一个epoch - 适配FasterRCNN"""
        self.model.train()
        
        # 初始化运行损失 - 增强FasterRCNN支持
        running_losses = {
            'total': 0.0, 'det': 0.0, 'enh': 0.0, 
            'enh_pixel': 0.0, 'enh_perceptual': 0.0, 'consistency': 0.0,
            'det_classifier': 0.0, 'det_box_reg': 0.0, 'det_objectness': 0.0, 'det_rpn_box_reg': 0.0
        }
        
        start_time = time.time()

        for i, (imgs, det_targets, enh_targets) in enumerate(dataloader):
            imgs = imgs.to(self.device)
            batch_targets = self._prepare_batch_targets(det_targets, enh_targets)

            self.optimizer.zero_grad(set_to_none=True)

            # 训练阶段返回辅助特征
            outputs = self.model(imgs, targets=batch_targets, return_aux=True)

            # 使用新的解包接口
            detection_outputs, enhanced_image, original_features, enhanced_features = \
                self._unpack_outputs(outputs)

            # 调用新损失函数接口
            total_loss, loss_dict = self.criterion(
                detection_outputs=detection_outputs,
                enhanced_image=enhanced_image, 
                targets=batch_targets,
                original_features=original_features,
                enhanced_features=enhanced_features
            )

            total_loss.backward()
            self.optimizer.step()

            # 累积损失 - 增强FasterRCNN支持
            running_losses['total'] += loss_dict['total']
            running_losses['det'] += loss_dict['detection']
            running_losses['enh'] += loss_dict['enhancement']
            running_losses['enh_pixel'] += loss_dict.get('enhancement_pixel', 0.0)
            running_losses['enh_perceptual'] += loss_dict.get('enhancement_perceptual', 0.0)
            running_losses['consistency'] += loss_dict['consistency']
            running_losses['det_classifier'] += loss_dict.get('detection_classifier', 0.0)
            running_losses['det_box_reg'] += loss_dict.get('detection_box_reg', 0.0)
            running_losses['det_objectness'] += loss_dict.get('detection_objectness', 0.0)
            running_losses['det_rpn_box_reg'] += loss_dict.get('detection_rpn_box_reg', 0.0)

            # 日志记录
            if (i + 1) % log_interval == 0:
                elapsed = time.time() - start_time
                num_batches = i + 1
                
                avg_total = running_losses['total'] / num_batches
                avg_det = running_losses['det'] / num_batches
                avg_enh = running_losses['enh'] / num_batches
                avg_consistency = running_losses['consistency'] / num_batches
                
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # 详细日志 - 显示FasterRCNN组件损失
                log_msg = (f"Epoch {epoch} Iter {i+1}/{len(dataloader)} - "
                          f"Total: {avg_total:.4f} | Det: {avg_det:.4f} | "
                          f"Enh: {avg_enh:.4f} | Cons: {avg_consistency:.4f} | "
                          f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s")
                
                # 如果启用了感知损失，显示详细信息
                if running_losses['enh_perceptual'] > 0:
                    avg_perceptual = running_losses['enh_perceptual'] / num_batches
                    avg_pixel = running_losses['enh_pixel'] / num_batches
                    log_msg += f" | Pixel: {avg_pixel:.4f} | Perc: {avg_perceptual:.4f}"
                
                # RPN相关损失
                if running_losses['det_objectness'] > 0:
                    avg_obj = running_losses['det_objectness'] / num_batches
                    avg_rpn_box = running_losses['det_rpn_box_reg'] / num_batches
                    log_msg += f" | Obj: {avg_obj:.4f} | RPN-Box: {avg_rpn_box:.4f}"

                # ROI Head相关损失  
                if running_losses['det_classifier'] > 0:
                    avg_cls = running_losses['det_classifier'] / num_batches
                    avg_roi_box = running_losses['det_box_reg'] / num_batches
                    log_msg += f" | Cls: {avg_cls:.4f} | ROI-Box: {avg_roi_box:.4f}"
                
                print(log_msg)

        # 计算epoch平均损失
        num_batches = len(dataloader)
        epoch_metrics = {
            'total_loss': running_losses['total'] / num_batches,
            'det_loss': running_losses['det'] / num_batches,
            'enh_loss': running_losses['enh'] / num_batches,
            'enh_pixel_loss': running_losses['enh_pixel'] / num_batches,
            'enh_perceptual_loss': running_losses['enh_perceptual'] / num_batches,
            'consistency_loss': running_losses['consistency'] / num_batches,
            'det_classifier': running_losses['det_classifier'] / num_batches,
            'det_box_reg': running_losses['det_box_reg'] / num_batches,
            'det_objectness': running_losses['det_objectness'] / num_batches,
            'det_rpn_box_reg': running_losses['det_rpn_box_reg'] / num_batches,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }

        # 更新历史记录
        self._update_history(epoch_metrics, 'train')
        
        return {
            'epoch_total_loss': round(float(epoch_metrics['total_loss']), 6),
            'epoch_det_loss': round(epoch_metrics['det_loss'], 6),
            'epoch_enh_loss': round(float(epoch_metrics['enh_loss']), 6),
            'epoch_enh_pixel_loss': round(float(epoch_metrics['enh_pixel_loss']), 6),
            'epoch_enh_perceptual_loss': round(float(epoch_metrics['enh_perceptual_loss']), 6),
            'epoch_consistency_loss': round(float(epoch_metrics['consistency_loss']), 6),
            'det_classifier': round(float(epoch_metrics['det_classifier']), 6),
            'det_box_reg': round(float(epoch_metrics['det_box_reg']), 6),
            'det_objectness': round(float(epoch_metrics['det_objectness']), 6),
            'det_rpn_box_reg': round(float(epoch_metrics['det_rpn_box_reg']), 6),
            'learning_rate': round(float(epoch_metrics['learning_rate']), 8)
        }

    def validate_epoch(self, val_dataloader, epoch: int) -> Dict[str, Any]:
        """验证epoch - 适配FasterRCNN"""
        self.model.eval()
        
        running_losses = {
            'total': 0.0, 'det': 0.0, 'enh': 0.0, 
            'enh_pixel': 0.0, 'enh_perceptual': 0.0, 'consistency': 0.0,
            'det_classifier':0.0, 'det_box_reg':0.0,
            'det_objectness': 0.0, 'det_rpn_box_reg': 0.0
        }

        with torch.no_grad():
            for imgs, det_targets, enh_targets in val_dataloader:
                imgs = imgs.to(self.device)
                batch_targets = self._prepare_batch_targets(det_targets, enh_targets)

                outputs = self.model(imgs, targets=batch_targets, return_aux=True)

                detection_outputs, enhanced_image, original_features, enhanced_features = \
                    self._unpack_outputs(outputs)

                total_loss, loss_dict = self.criterion(
                    detection_outputs=detection_outputs,
                    enhanced_image=enhanced_image,
                    targets=batch_targets,
                    original_features=original_features,
                    enhanced_features=enhanced_features
                )

                # 累积验证损失
                running_losses['total'] += loss_dict['total']
                running_losses['det'] += loss_dict['detection']
                running_losses['enh'] += loss_dict['enhancement']
                running_losses['enh_pixel'] += loss_dict.get('enhancement_pixel', 0.0)
                running_losses['enh_perceptual'] += loss_dict.get('enhancement_perceptual', 0.0)
                running_losses['consistency'] += loss_dict['consistency']
                running_losses['det_classifier'] += loss_dict.get('detection_classifier', 0.0)
                running_losses['det_box_reg'] += loss_dict.get('detection_box_reg', 0.0)
                running_losses['det_objectness'] += loss_dict.get('detection_objectness', 0.0)
                running_losses['det_rpn_box_reg'] += loss_dict.get('detection_rpn_box_reg', 0.0)

        # 计算验证平均损失
        num_batches = len(val_dataloader)
        val_metrics = {
            'total_loss': running_losses['total'] / num_batches,
            'det_loss': running_losses['det'] / num_batches,
            'enh_loss': running_losses['enh'] / num_batches,
            'enh_pixel_loss': running_losses['enh_pixel'] / num_batches,
            'enh_perceptual_loss': running_losses['enh_perceptual'] / num_batches,
            'consistency_loss': running_losses['consistency'] / num_batches,
            'det_classifier': running_losses['det_classifier'] / num_batches,
            'det_box_reg': running_losses['det_box_reg'] / num_batches,
            'det_objectness': running_losses['det_objectness'] / num_batches,
            'det_rpn_box_reg': running_losses['det_rpn_box_reg'] / num_batches
        }

        self._update_history(val_metrics, 'val')
        
        return {
            'val_total_loss': round(float(val_metrics['total_loss']), 6),
            'val_det_loss': round(float(val_metrics['det_loss']), 6),
            'val_enh_loss': round(float(val_metrics['enh_loss']), 6),
            'val_enh_pixel_loss': round(float(val_metrics['enh_pixel_loss']), 6),
            'val_enh_perceptual_loss': round(float(val_metrics['enh_perceptual_loss']), 6),
            'val_consistency_loss': round(float(val_metrics['consistency_loss']), 6),
            'det_classifier': round(float(val_metrics['det_classifier']), 6),
            'det_box_reg': round(float(val_metrics['det_box_reg']), 6),
            'val_det_objectness': round(float(val_metrics['det_objectness']), 6),
            'val_det_rpn_box_reg': round(float(val_metrics['det_rpn_box_reg']), 6)
        }

    def _update_history(self, metrics: Dict[str, float], phase: str):
        """更新历史记录 - 增强FasterRCNN支持"""
        prefix = 'train' if phase == 'train' else 'val'
        
        self.history[f'{prefix}_total_loss'].append(metrics['total_loss'])
        self.history[f'{prefix}_det_loss'].append(metrics['det_loss'])
        self.history[f'{prefix}_enh_loss'].append(metrics['enh_loss'])
        self.history[f'{prefix}_enh_pixel_loss'].append(metrics['enh_pixel_loss'])
        self.history[f'{prefix}_enh_perceptual_loss'].append(metrics['enh_perceptual_loss'])
        self.history[f'{prefix}_consistency_loss'].append(metrics['consistency_loss'])
        
        # FasterRCNN组件损失
        self.history[f'{prefix}_det_classifier'].append(metrics.get('det_classifier', 0.0))
        self.history[f'{prefix}_det_box_reg'].append(metrics.get('det_box_reg', 0.0)) 
        self.history[f'{prefix}_det_objectness'].append(metrics.get('det_objectness', 0.0))
        self.history[f'{prefix}_det_rpn_box_reg'].append(metrics.get('det_rpn_box_reg', 0.0))
        
        if phase == 'train':
            self.history['learning_rates'].append(metrics['learning_rate'])

    def plot_training_curves(self, save_path: str = None):
        """绘制训练曲线 - 增强FasterRCNN版本"""
        if save_path is None:
            save_path = "pics/visualization/training_curves.png"
        
        epochs = range(1, len(self.history['train_total_loss']) + 1)
        
        plt.figure(figsize=(24, 12))
        
        # 子图1: 总损失
        plt.subplot(2, 3, 1)
        plt.plot(epochs, self.history['train_total_loss'], 'b-', label='Train Total', linewidth=2)
        if self.history['val_total_loss']:
            plt.plot(epochs, self.history['val_total_loss'], 'r-', label='Val Total', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Total Loss'); plt.title('Total Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图2: 检测损失
        plt.subplot(2, 3, 2)
        plt.plot(epochs, self.history['train_det_loss'], 'g-', label='Train Det', linewidth=2)
        if self.history['val_det_loss']:
            plt.plot(epochs, self.history['val_det_loss'], 'orange', label='Val Det', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Detection Loss'); plt.title('Detection Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图3: 增强损失
        plt.subplot(2, 3, 3)
        plt.plot(epochs, self.history['train_enh_loss'], 'purple', label='Train Enh', linewidth=2)
        if self.history['val_enh_loss']:
            plt.plot(epochs, self.history['val_enh_loss'], 'brown', label='Val Enh', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Enhancement Loss'); plt.title('Enhancement Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图4: 检测损失分解 - 修复版本
        plt.subplot(2, 3, 4)

        # 绘制训练集检测损失组件
        # 1. RPN相关损失
        if any(loss > 0 for loss in self.history['train_det_objectness']):
            plt.plot(epochs, self.history['train_det_objectness'], 'red', label='Train Obj (RPN)', linewidth=2, linestyle='-')
            plt.plot(epochs, self.history['train_det_rpn_box_reg'], 'blue', label='Train RPN Box', linewidth=2, linestyle='-')

        # 2. ROI Head相关损失 - 需要检查这些键是否存在
        if 'train_det_classifier' in self.history and any(loss > 0 for loss in self.history['train_det_classifier']):
            plt.plot(epochs, self.history['train_det_classifier'], 'green', label='Train Cls (ROI)', linewidth=2, linestyle='-')
            plt.plot(epochs, self.history['train_det_box_reg'], 'purple', label='Train ROI Box', linewidth=2, linestyle='-')

        # 绘制验证集检测损失组件
        # 3. 验证集RPN相关损失
        if self.history.get('val_det_objectness') and any(loss > 0 for loss in self.history['val_det_objectness']):
            plt.plot(epochs, self.history['val_det_objectness'], 'pink', label='Val Obj (RPN)', linewidth=1, linestyle='--')
        if self.history.get('val_det_rpn_box_reg') and any(loss > 0 for loss in self.history['val_det_rpn_box_reg']):
            plt.plot(epochs, self.history['val_det_rpn_box_reg'], 'cyan', label='Val RPN Box', linewidth=1, linestyle='--')

        # 4. 验证集ROI Head相关损失
        if self.history.get('val_det_classifier') and any(loss > 0 for loss in self.history['val_det_classifier']):
            plt.plot(epochs, self.history['val_det_classifier'], 'lightgreen', label='Val Cls (ROI)', linewidth=1, linestyle='--')
        if self.history.get('val_det_box_reg') and any(loss > 0 for loss in self.history['val_det_box_reg']):
            plt.plot(epochs, self.history['val_det_box_reg'], 'violet', label='Val ROI Box', linewidth=1, linestyle='--')

        plt.xlabel('Epoch')
        plt.ylabel('Detection Components')
        plt.title('Detection Loss Components (RPN + ROI Head)')
        plt.legend(fontsize=8, loc='upper right')
        plt.grid(True, alpha=0.3)
        
        # 子图5: 增强损失分解
        plt.subplot(2, 3, 5)
        plt.plot(epochs, self.history['train_enh_pixel_loss'], 'cyan', label='Train Pixel', linewidth=2)
        if self.history['val_enh_pixel_loss']:
            plt.plot(epochs, self.history['val_enh_pixel_loss'], 'blue', label='Val Pixel', linewidth=2)
        if any(loss > 0 for loss in self.history['train_enh_perceptual_loss']):
            plt.plot(epochs, self.history['train_enh_perceptual_loss'], 'magenta', label='Train Perceptual', linewidth=2)
            if self.history['val_enh_perceptual_loss']:
                plt.plot(epochs, self.history['val_enh_perceptual_loss'], 'red', label='Val Perceptual', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Enhancement Components'); plt.title('Enhancement Loss Components')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图6: 一致性损失
        plt.subplot(2, 3, 6)
        plt.plot(epochs, self.history['train_consistency_loss'], 'teal', label='Train Cons', linewidth=2)
        if self.history['val_consistency_loss']:
            plt.plot(epochs, self.history['val_consistency_loss'], 'coral', label='Val Cons', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Consistency Loss'); plt.title('Consistency Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        '''# 子图7: 学习率
        plt.subplot(2, 4, 7)
        plt.plot(epochs, self.history['learning_rates'], 'gold', label='Learning Rate', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Learning Rate'); plt.title('Learning Rate Schedule')
        plt.legend(); plt.grid(True, alpha=0.3)'''
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"训练曲线已保存到: {save_path}")

    def save_checkpoint(self, epoch: int, best_val_loss: float = None):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_val_loss': best_val_loss
        }
        
        checkpoint_path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        print(f"检查点已保存: {checkpoint_path}")
        
        return checkpoint_path