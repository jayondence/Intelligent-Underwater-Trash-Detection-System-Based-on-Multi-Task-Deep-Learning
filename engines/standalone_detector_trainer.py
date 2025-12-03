# engines/standalone_detector_trainer.py
import time
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import torch
import matplotlib.pyplot as plt
import numpy as np

class DetectionTrainer:
    """
    纯检测任务训练器 - 完整版本
    只负责编码器和检测头的训练，正确使用FasterRCNN内部损失
    """
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 criterion=None, device: torch.device = torch.device('cpu'),
                 log_interval: int = 100, save_dir: str = 'checkpoints_detection', 
                 scheduler=None, config: Dict = None):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.log_interval = log_interval
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.scheduler = scheduler
        self.config = config or {}
        
        # 使用修复后的损失函数
        if criterion is None:
            try:
                from losses.FasterRCNN_loss import StandaloneDetectionLoss
                self.criterion = StandaloneDetectionLoss()
            except ImportError:
                # 回退到基础损失处理
                self.criterion = self._default_criterion
                print("⚠️ 使用默认损失处理，建议安装FasterRCNN_loss")
        else:
            self.criterion = criterion

        # 完整的损失记录
        self.history = {
            # 训练损失
            'train_total_loss': [],
            'train_det_classifier': [], 
            'train_det_box_reg': [],
            'train_det_objectness': [], 
            'train_det_rpn_box_reg': [],
            
            # 验证损失
            'val_total_loss': [],
            'val_det_classifier': [], 
            'val_det_box_reg': [],
            'val_det_objectness': [], 
            'val_det_rpn_box_reg': [],
            
            # 学习率
            'learning_rates': [],
            
            # 训练指标
            'epoch_times': [],
            'best_val_loss': float('inf')
        }
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

    def _default_criterion(self, detection_outputs, targets=None):
        """默认损失处理 - 直接使用FasterRCNN内部损失"""
        if isinstance(detection_outputs, dict) and any(key.startswith('loss_') for key in detection_outputs.keys()):
            # 训练模式：直接求和内部损失
            total_loss = sum(loss for loss in detection_outputs.values())
            loss_details = {
                'loss_classifier': detection_outputs.get('loss_classifier', torch.tensor(0.0)).item(),
                'loss_box_reg': detection_outputs.get('loss_box_reg', torch.tensor(0.0)).item(),
                'loss_objectness': detection_outputs.get('loss_objectness', torch.tensor(0.0)).item(),
                'loss_rpn_box_reg': detection_outputs.get('loss_rpn_box_reg', torch.tensor(0.0)).item()
            }
            return total_loss, loss_details
        else:
            # 推理模式：返回0损失
            return torch.tensor(0.0), {
                'loss_classifier': 0.0,
                'loss_box_reg': 0.0,
                'loss_objectness': 0.0,
                'loss_rpn_box_reg': 0.0
            }

    def _prepare_batch_targets(self, det_targets):
        """准备批次目标 - 标准 FasterRCNN 格式"""
        batch_targets = []
        for t in det_targets:
            target_dict = {
                'boxes': t['boxes'].to(self.device),
                'labels': t['labels'].to(self.device)
            }
            batch_targets.append(target_dict)
        return batch_targets

    def train_epoch(self, dataloader, epoch: int, log_interval: int = None) -> Dict[str, Any]:
        """训练一个epoch - 仅检测"""
        self.model.train()
        self.current_epoch = epoch
        
        if log_interval is None:
            log_interval = self.log_interval

        # 初始化统计数据
        running_losses = {
            'total': 0.0,
            'classifier': 0.0, 
            'box_reg': 0.0, 
            'objectness': 0.0, 
            'rpn_box_reg': 0.0
        }
        
        start_time = time.time()
        epoch_start_time = time.time()

        # 遍历数据加载器
        for batch_idx, (imgs, det_targets) in enumerate(dataloader):
            self.global_step += 1
            
            # 将图片列表移动到设备
            imgs = [img.to(self.device) for img in imgs]
            batch_targets = self._prepare_batch_targets(det_targets)

            self.optimizer.zero_grad(set_to_none=True)

            # FasterRCNN 在训练模式下返回损失字典
            detection_outputs = self.model(imgs, batch_targets)
            
            # 使用损失函数处理
            total_loss, loss_details = self.criterion(detection_outputs, batch_targets)

            total_loss.backward()
            
            # 梯度裁剪（可选）
            if self.config.get('training', {}).get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['training']['grad_clip']
                )
                
            self.optimizer.step()

            # 累积损失数值
            loss_val = total_loss.item()
            running_losses['total'] += loss_val
            running_losses['classifier'] += loss_details.get('loss_classifier', 0.0)
            running_losses['box_reg'] += loss_details.get('loss_box_reg', 0.0)
            running_losses['objectness'] += loss_details.get('loss_objectness', 0.0)
            running_losses['rpn_box_reg'] += loss_details.get('loss_rpn_box_reg', 0.0)

            # 日志打印
            if (batch_idx + 1) % log_interval == 0:
                elapsed = time.time() - start_time
                batches_done = batch_idx + 1
                
                avg_total = running_losses['total'] / batches_done
                current_lr = self.optimizer.param_groups[0]['lr']
                
                # 基础日志
                log_msg = (f"Epoch {epoch} [{batches_done}/{len(dataloader)}] - "
                        f"Total: {avg_total:.4f} | LR: {current_lr:.2e} | Time: {elapsed:.1f}s")

                # 详细损失信息 - 显示所有四个FasterRCNN损失组件
                # RPN损失
                avg_obj = running_losses['objectness'] / batches_done
                avg_rpn = running_losses['rpn_box_reg'] / batches_done

                # ROI Head损失
                avg_cls = running_losses['classifier'] / batches_done
                avg_box = running_losses['box_reg'] / batches_done

                log_msg += (f" | Obj: {avg_obj:.4f} | RPN: {avg_rpn:.4f}"
                        f" | Cls: {avg_cls:.4f} | ROI-Box: {avg_box:.4f}")

                print(log_msg)

                start_time = time.time()  # 重置计时器

        # 计算本轮平均指标
        num_batches = len(dataloader)
        epoch_metrics = {
            'total_loss': running_losses['total'] / num_batches,
            'det_classifier': running_losses['classifier'] / num_batches,
            'det_box_reg': running_losses['box_reg'] / num_batches,
            'det_objectness': running_losses['objectness'] / num_batches,
            'det_rpn_box_reg': running_losses['rpn_box_reg'] / num_batches,
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'epoch_time': time.time() - epoch_start_time
        }

        self._update_history(epoch_metrics, 'train')
        
        # 学习率调度
        if self.scheduler is not None:
            self.scheduler.step()
        
        return {k: round(v, 6) for k, v in epoch_metrics.items()}

    def validate_epoch(self, val_dataloader, epoch: int) -> Dict[str, Any]:
        """验证epoch - 计算验证集损失"""
        # 保持train模式以获取损失，但使用no_grad禁止梯度
        self.model.train() 
        
        running_losses = {
            'total': 0.0,
            'classifier': 0.0, 
            'box_reg': 0.0, 
            'objectness': 0.0, 
            'rpn_box_reg': 0.0
        }

        val_start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, (imgs, det_targets) in enumerate(val_dataloader):
                imgs = [img.to(self.device) for img in imgs]
                batch_targets = self._prepare_batch_targets(det_targets)

                # 获取损失
                detection_outputs = self.model(imgs, batch_targets)
                total_loss, loss_details = self.criterion(detection_outputs, batch_targets)

                # 累积
                running_losses['total'] += total_loss.item()
                running_losses['classifier'] += loss_details.get('loss_classifier', 0.0)
                running_losses['box_reg'] += loss_details.get('loss_box_reg', 0.0)
                running_losses['objectness'] += loss_details.get('loss_objectness', 0.0)
                running_losses['rpn_box_reg'] += loss_details.get('loss_rpn_box_reg', 0.0)

        # 计算平均值
        num_batches = len(val_dataloader)
        val_metrics = {
            'total_loss': running_losses['total'] / num_batches,
            'det_classifier': running_losses['classifier'] / num_batches,
            'det_box_reg': running_losses['box_reg'] / num_batches,
            'det_objectness': running_losses['objectness'] / num_batches,
            'det_rpn_box_reg': running_losses['rpn_box_reg'] / num_batches,
            'epoch_time': time.time() - val_start_time
        }

        self._update_history(val_metrics, 'val')
        
        # 更新最佳损失
        if val_metrics['total_loss'] < self.best_val_loss:
            self.best_val_loss = val_metrics['total_loss']
            self.history['best_val_loss'] = self.best_val_loss
        
        return {f'val_{k}': round(v, 6) for k, v in val_metrics.items()}

    def _update_history(self, metrics: Dict[str, float], phase: str):
        """更新历史记录"""
        prefix = 'train' if phase == 'train' else 'val'
        
        self.history[f'{prefix}_total_loss'].append(metrics['total_loss'])
        
        # 记录组件损失
        self.history[f'{prefix}_det_classifier'].append(metrics.get('det_classifier', 0.0))
        self.history[f'{prefix}_det_box_reg'].append(metrics.get('det_box_reg', 0.0))
        self.history[f'{prefix}_det_objectness'].append(metrics.get('det_objectness', 0.0))
        self.history[f'{prefix}_det_rpn_box_reg'].append(metrics.get('det_rpn_box_reg', 0.0))
        
        if phase == 'train':
            self.history['learning_rates'].append(metrics['learning_rate'])
            self.history['epoch_times'].append(metrics.get('epoch_time', 0.0))

    def plot_training_curves(self, save_path: str = None):
        """绘制训练曲线 - 完整版本"""
        if save_path is None:
            save_path = self.save_dir / "training_curves.png"
        
        # 确保目录存在
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        epochs = range(1, len(self.history['train_total_loss']) + 1)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # 子图1: 总损失
        axes[0].plot(epochs, self.history['train_total_loss'], 'b-', label='Train Total', linewidth=2)
        if self.history['val_total_loss']:
            axes[0].plot(epochs, self.history['val_total_loss'], 'r-', label='Val Total', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Total Loss')
        axes[0].set_title('Total Loss Curve')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 子图2: RPN损失（修复版，包含两个组件）
        axes[1].plot(epochs, self.history['train_det_objectness'], 'red', label='Train Objectness', linewidth=2)
        axes[1].plot(epochs, self.history['train_det_rpn_box_reg'], 'blue', label='Train RPN Box', linewidth=2)
        if self.history['val_det_objectness']:
            axes[1].plot(epochs, self.history['val_det_objectness'], 'pink', label='Val Objectness', linewidth=1, linestyle='--')
        if self.history['val_det_rpn_box_reg']:
            axes[1].plot(epochs, self.history['val_det_rpn_box_reg'], 'cyan', label='Val RPN Box', linewidth=1, linestyle='--')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('RPN Loss Components')
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.3)
        
        # 子图3: ROI Head损失（新增）
        axes[2].plot(epochs, self.history['train_det_classifier'], 'green', label='Train Classifier', linewidth=2)
        axes[2].plot(epochs, self.history['train_det_box_reg'], 'purple', label='Train ROI Box', linewidth=2)
        if self.history.get('val_det_classifier') and len(self.history['val_det_classifier']) > 0:
            axes[2].plot(epochs, self.history['val_det_classifier'], 'lightgreen', label='Val Classifier', linewidth=1, linestyle='--')
        if self.history.get('val_det_box_reg') and len(self.history['val_det_box_reg']) > 0:
            axes[2].plot(epochs, self.history['val_det_box_reg'], 'violet', label='Val ROI Box', linewidth=1, linestyle='--')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Loss')
        axes[2].set_title('ROI Head Loss Components')
        axes[2].legend(fontsize=9)
        axes[2].grid(True, alpha=0.3)
        
        # 子图4: 综合检测损失对比
        axes[3].plot(epochs, self.history['train_det_objectness'], 'red', alpha=0.6, label='Train Objectness', linewidth=1)
        axes[3].plot(epochs, self.history['train_det_classifier'], 'green', alpha=0.6, label='Train Classifier', linewidth=1)
        if self.history['val_det_objectness']:
            axes[3].plot(epochs, self.history['val_det_objectness'], 'pink', alpha=0.4, label='Val Objectness', linewidth=0.5, linestyle='--')
        if self.history.get('val_det_classifier') and len(self.history['val_det_classifier']) > 0:
            axes[3].plot(epochs, self.history['val_det_classifier'], 'lightgreen', alpha=0.4, label='Val Classifier', linewidth=0.5, linestyle='--')
        axes[3].set_xlabel('Epoch')
        axes[3].set_ylabel('Classification Loss')
        axes[3].set_title('Classification Loss Comparison')
        axes[3].legend(fontsize=8)
        axes[3].grid(True, alpha=0.3)
        
        # 子图5: 回归损失对比
        axes[4].plot(epochs, self.history['train_det_rpn_box_reg'], 'blue', alpha=0.6, label='Train RPN Box', linewidth=1)
        axes[4].plot(epochs, self.history['train_det_box_reg'], 'purple', alpha=0.6, label='Train ROI Box', linewidth=1)
        if self.history['val_det_rpn_box_reg']:
            axes[4].plot(epochs, self.history['val_det_rpn_box_reg'], 'cyan', alpha=0.4, label='Val RPN Box', linewidth=0.5, linestyle='--')
        if self.history.get('val_det_box_reg') and len(self.history['val_det_box_reg']) > 0:
            axes[4].plot(epochs, self.history['val_det_box_reg'], 'violet', alpha=0.4, label='Val ROI Box', linewidth=0.5, linestyle='--')
        axes[4].set_xlabel('Epoch')
        axes[4].set_ylabel('Regression Loss')
        axes[4].set_title('Regression Loss Comparison')
        axes[4].legend(fontsize=8)
        axes[4].grid(True, alpha=0.3)
        
        # 子图6: 四个损失组件综合对比图
        axes[5].plot(epochs, self.history['train_det_objectness'], 'red', label='Train Objectness', linewidth=2, alpha=0.8)
        axes[5].plot(epochs, self.history['train_det_rpn_box_reg'], 'blue', label='Train RPN Box', linewidth=2, alpha=0.8)
        axes[5].plot(epochs, self.history['train_det_classifier'], 'green', label='Train Classifier', linewidth=2, alpha=0.8)
        axes[5].plot(epochs, self.history['train_det_box_reg'], 'purple', label='Train ROI Box', linewidth=2, alpha=0.8)

        # 如果验证损失存在，添加验证损失对比
        if self.history['val_det_objectness']:
            axes[5].plot(epochs, self.history['val_det_objectness'], 'pink', label='Val Objectness', 
                        linewidth=1, linestyle='--', alpha=0.6)
        if self.history['val_det_rpn_box_reg']:
            axes[5].plot(epochs, self.history['val_det_rpn_box_reg'], 'cyan', label='Val RPN Box', 
                        linewidth=1, linestyle='--', alpha=0.6)
        if self.history.get('val_det_classifier') and len(self.history['val_det_classifier']) > 0:
            axes[5].plot(epochs, self.history['val_det_classifier'], 'lightgreen', label='Val Classifier', 
                        linewidth=1, linestyle='--', alpha=0.6)
        if self.history.get('val_det_box_reg') and len(self.history['val_det_box_reg']) > 0:
            axes[5].plot(epochs, self.history['val_det_box_reg'], 'violet', label='Val ROI Box', 
                        linewidth=1, linestyle='--', alpha=0.6)

        axes[5].set_xlabel('Epoch')
        axes[5].set_ylabel('Loss Value')
        axes[5].set_title('FasterRCNN All Loss Components Comparison')
        axes[5].legend(fontsize=8, loc='upper right', ncol=2)
        axes[5].grid(True, alpha=0.3)

        # 可选：添加对数尺度，如果损失值范围差异很大
        # axes[5].set_yscale('log')
        # axes[5].set_title('FasterRCNN All Loss Components (Log Scale)')

    def save_checkpoint(self, epoch: int, train_metrics: Dict = None, val_metrics: Dict = None):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'history': self.history,
            'best_val_loss': self.best_val_loss,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'config': self.config
        }
        
        # 常规检查点
        checkpoint_path = self.save_dir / f'det_checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # 最佳检查点
        if val_metrics and val_metrics.get('val_total_loss', float('inf')) <= self.best_val_loss:
            best_checkpoint_path = self.save_dir / 'det_checkpoint_best.pth'
            torch.save(checkpoint, best_checkpoint_path)
            print(f"🏆 最佳模型已保存: {best_checkpoint_path} (val_loss: {val_metrics['val_total_loss']:.4f})")
        
        print(f"💾 检测模型检查点已保存: {checkpoint_path}")
        
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.history = checkpoint['history']
        self.best_val_loss = checkpoint['best_val_loss']
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f"✅ 检查点加载成功: {checkpoint_path}")
        print(f"   恢复训练: epoch {self.current_epoch}, global_step {self.global_step}")

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.history['train_total_loss']:
            return {"status": "尚未开始训练"}
        
        return {
            "status": "训练完成" if self.current_epoch > 0 else "训练中",
            "current_epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.history['train_total_loss'][-1] if self.history['train_total_loss'] else None,
            "final_val_loss": self.history['val_total_loss'][-1] if self.history['val_total_loss'] else None,
            "total_training_time": sum(self.history['epoch_times']),
            "average_epoch_time": np.mean(self.history['epoch_times']) if self.history['epoch_times'] else 0
        }

    def print_training_summary(self):
        """打印训练摘要"""
        summary = self.get_training_summary()
        print("\n" + "="*50)
        print("🎯 训练摘要")
        print("="*50)
        for key, value in summary.items():
            print(f"{key:20}: {value}")
        print("="*50)


# 工具函数
def create_detection_trainer(model, train_loader, val_loader, config):
    """创建检测训练器的工厂函数"""
    from utils.training import create_optimizer_improved, create_scheduler_improved
    
    # 优化器
    optimizer = create_optimizer_improved(model, config['training'])
    
    # 学习率调度器
    scheduler = create_scheduler_improved(optimizer, config['training'])
    
    # 设备
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
    
    # 训练器
    trainer = DetectionTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        config=config,
        log_interval=config['training'].get('log_interval', 20),
        save_dir=config['training'].get('save_dir', 'checkpoints_detection')
    )
    
    return trainer