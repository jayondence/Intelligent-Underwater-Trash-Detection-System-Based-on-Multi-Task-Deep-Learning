# engines/detection_trainer.py
import time
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import torch
import matplotlib.pyplot as plt

class DetectionTrainer:
    """
    纯检测任务训练器
    只负责编码器和检测头的训练
    """
    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 criterion=None, device: torch.device = torch.device('cpu'),
                 log_interval: int = 100, save_dir: str = 'checkpoints_detection', scheduler=None):
        self.model = model
        self.optimizer = optimizer
        # 注意：FasterRCNN 内部计算损失，通常不需要外部 criterion，保留此参数仅为兼容性
        self.criterion = criterion 
        self.device = device
        self.log_interval = log_interval
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        self.scheduler = scheduler

        # 损失记录 - 仅保留检测相关
        self.history = {
            'train_total_loss': [], 
            # 细分检测损失组件
            'train_det_classifier': [], 'train_det_box_reg': [],
            'train_det_objectness': [], 'train_det_rpn_box_reg': [],
            
            'val_total_loss': [], 
            'val_det_classifier': [], 'val_det_box_reg': [],
            'val_det_objectness': [], 'val_det_rpn_box_reg': [],
            
            'learning_rates': []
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

    def train_epoch(self, dataloader, epoch: int, log_interval: int = 100) -> Dict[str, Any]:
        """训练一个epoch - 仅检测"""
        self.model.train()
        
        # 初始化统计数据
        running_losses = {
            'total': 0.0,
            'classifier': 0.0, 'box_reg': 0.0, 
            'objectness': 0.0, 'rpn_box_reg': 0.0
        }
        
        start_time = time.time()

        # 遍历数据加载器
        # 注意：这里我们解包时忽略第三个参数 (enh_targets)
        for i, (imgs, det_targets) in enumerate(dataloader):
            # 将图片列表移动到设备
            imgs = list(img.to(self.device) for img in imgs)
            batch_targets = self._prepare_batch_targets(det_targets)

            self.optimizer.zero_grad(set_to_none=True)

            # FasterRCNN 在训练模式下，输入 (imgs, targets) 会直接返回损失字典
            loss_dict = self.model(imgs, batch_targets)

            # 计算总损失
            losses = sum(loss for loss in loss_dict.values())

            losses.backward()
            self.optimizer.step()

            # 累积损失数值
            loss_val = losses.item()
            running_losses['total'] += loss_val
            
            # 记录各个组件的损失 (如果存在)
            running_losses['classifier'] += loss_dict.get('loss_classifier', torch.tensor(0.0)).item()
            running_losses['box_reg'] += loss_dict.get('loss_box_reg', torch.tensor(0.0)).item()
            running_losses['objectness'] += loss_dict.get('loss_objectness', torch.tensor(0.0)).item()
            running_losses['rpn_box_reg'] += loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0)).item()

            # 日志打印
            if (i + 1) % log_interval == 0:
                elapsed = time.time() - start_time
                num_batches = i + 1
                
                avg_total = running_losses['total'] / num_batches
                current_lr = self.optimizer.param_groups[0]['lr']
                
                log_msg = (f"Epoch {epoch} Iter {i+1}/{len(dataloader)} - "
                          f"Total: {avg_total:.4f} | LR: {current_lr:.6f} | Time: {elapsed:.1f}s")
                
                # 添加详细信息
                if running_losses['classifier'] > 0:
                    avg_cls = running_losses['classifier'] / num_batches
                    avg_box = running_losses['box_reg'] / num_batches
                    avg_obj = running_losses['objectness'] / num_batches
                    avg_rpn = running_losses['rpn_box_reg'] / num_batches
                    log_msg += f" | Cls: {avg_cls:.4f} | Box: {avg_box:.4f} | Obj: {avg_obj:.4f} | RPN: {avg_rpn:.4f}"
                
                print(log_msg)

        # 计算本轮平均指标
        num_batches = len(dataloader)
        epoch_metrics = {
            'total_loss': running_losses['total'] / num_batches,
            'det_classifier': running_losses['classifier'] / num_batches,
            'det_box_reg': running_losses['box_reg'] / num_batches,
            'det_objectness': running_losses['objectness'] / num_batches,
            'det_rpn_box_reg': running_losses['rpn_box_reg'] / num_batches,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }

        self._update_history(epoch_metrics, 'train')
        
        return {k: round(v, 6) for k, v in epoch_metrics.items()}

    def validate_epoch(self, val_dataloader, epoch: int) -> Dict[str, Any]:
        """验证epoch - 计算验证集损失"""
        # ⚠️ 特别注意：
        # 标准 FasterRCNN 在 eval() 模式下只返回预测框，不返回 Loss。
        # 为了监控验证集的 Loss，我们需要保持 model.train() 模式，
        # 但使用 torch.no_grad() 来禁止梯度更新。
        self.model.train() 
        
        running_losses = {
            'total': 0.0,
            'classifier': 0.0, 'box_reg': 0.0, 
            'objectness': 0.0, 'rpn_box_reg': 0.0
        }

        with torch.no_grad():
            for imgs, det_targets in val_dataloader:
                imgs = list(img.to(self.device) for img in imgs)
                batch_targets = self._prepare_batch_targets(det_targets)

                # 获取损失
                loss_dict = self.model(imgs, batch_targets)
                losses = sum(loss for loss in loss_dict.values())

                # 累积
                running_losses['total'] += losses.item()
                running_losses['classifier'] += loss_dict.get('loss_classifier', torch.tensor(0.0)).item()
                running_losses['box_reg'] += loss_dict.get('loss_box_reg', torch.tensor(0.0)).item()
                running_losses['objectness'] += loss_dict.get('loss_objectness', torch.tensor(0.0)).item()
                running_losses['rpn_box_reg'] += loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0)).item()

        # 计算平均值
        num_batches = len(val_dataloader)
        val_metrics = {
            'total_loss': running_losses['total'] / num_batches,
            'det_classifier': running_losses['classifier'] / num_batches,
            'det_box_reg': running_losses['box_reg'] / num_batches,
            'det_objectness': running_losses['objectness'] / num_batches,
            'det_rpn_box_reg': running_losses['rpn_box_reg'] / num_batches
        }

        self._update_history(val_metrics, 'val')
        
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

    def plot_training_curves(self, save_path: str = None):
        """绘制训练曲线 - 仅检测版本"""
        if save_path is None:
            save_path = "pics/visualization/detection_curves.png"
        
        # 确保目录存在
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        epochs = range(1, len(self.history['train_total_loss']) + 1)
        
        plt.figure(figsize=(16, 12))
        
        # 子图1: 总损失
        plt.subplot(2, 2, 1)
        plt.plot(epochs, self.history['train_total_loss'], 'b-', label='Train Total', linewidth=2)
        if self.history['val_total_loss']:
            plt.plot(epochs, self.history['val_total_loss'], 'r-', label='Val Total', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('Total Loss'); plt.title('Total Loss Curve')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图2: 分类损失 (Classifier + Objectness)
        plt.subplot(2, 2, 2)
        plt.plot(epochs, self.history['train_det_classifier'], 'g-', label='Train Cls', linewidth=2)
        plt.plot(epochs, self.history['train_det_objectness'], 'lime', label='Train Obj', linewidth=2)
        if self.history['val_det_classifier']:
            plt.plot(epochs, self.history['val_det_classifier'], 'orange', label='Val Cls', linewidth=1, linestyle='--')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Classification Losses')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图3: 回归损失 (Box + RPN)
        plt.subplot(2, 2, 3)
        plt.plot(epochs, self.history['train_det_box_reg'], 'purple', label='Train Box', linewidth=2)
        plt.plot(epochs, self.history['train_det_rpn_box_reg'], 'magenta', label='Train RPN', linewidth=2)
        if self.history['val_det_box_reg']:
            plt.plot(epochs, self.history['val_det_box_reg'], 'brown', label='Val Box', linewidth=1, linestyle='--')
        plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Regression Losses')
        plt.legend(); plt.grid(True, alpha=0.3)
        
        # 子图4: 学习率
        plt.subplot(2, 2, 4)
        plt.plot(epochs, self.history['learning_rates'], 'gold', label='Learning Rate', linewidth=2)
        plt.xlabel('Epoch'); plt.ylabel('LR'); plt.title('Learning Rate Schedule')
        plt.legend(); plt.grid(True, alpha=0.3)
        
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
        
        checkpoint_path = self.save_dir / f'det_checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        print(f"检测模型检查点已保存: {checkpoint_path}")
        
        return checkpoint_path