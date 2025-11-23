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
        self.scheduler = scheduler # 🎯 保存调度器


    # 一致性损失记录
        self.history = {
        'train_total_loss': [], 'train_det_loss': [], 'train_enh_loss': [], 'train_consistency_loss': [],
        'val_total_loss': [], 'val_det_loss': [], 'val_enh_loss': [], 'val_consistency_loss': [],
        'learning_rates': []
    }

    def _prepare_batch_targets(self, det_targets, enh_targets):
        batch_targets = []
        for b in range(len(det_targets)):
            t = det_targets[b]
            t2 = {
                'boxes': t['boxes'].to(self.device),
                'labels': t['labels'].to(self.device),
                'enh_image': enh_targets[b].to(self.device)
            }
            batch_targets.append(t2)
        return batch_targets

    def _unpack_outputs(self, outputs: Dict[str, Any]):
        # 兼容不同键名
        # 检测多尺度输出作为 obj_logits 列表传入损失
        if 'preds' in outputs:
            obj_logits = outputs['preds']
        elif 'obj_logits' in outputs:
            obj_logits = outputs['obj_logits']
        else:
            raise KeyError("模型输出中未找到 'preds' 或 'obj_logits'")

        # 可选项：分类 logits 和 box_reg 若没有则为 None
        cls_logits = outputs.get('cls_logits', None)
        box_reg = outputs.get('box_reg', None)

        # 增强分支输出
        enh_img = outputs.get('enhanced_img', outputs.get('enh_img', None))
        if enh_img is None:
            raise KeyError("模型输出中未找到 'enhanced_img' 或 'enh_img'")

        # 一致性特征（只有在 return_aux=True 时才存在）
        original_features = outputs.get('original_features', None)
        enhanced_features = outputs.get('enhanced_features', None)

        return obj_logits, box_reg, enh_img, cls_logits, original_features, enhanced_features

    def train_epoch(self, dataloader, epoch: int, log_interval) -> Dict[str, Any]:
        self.model.train()
        running_total, running_det, running_enh, running_consistency = 0.0, 0.0, 0.0, 0.0
        start_time = time.time()

        for i, (imgs, det_targets, enh_targets) in enumerate(dataloader):
            imgs = imgs.to(self.device)
            batch_targets = self._prepare_batch_targets(det_targets, enh_targets)

            self.optimizer.zero_grad(set_to_none=True)

            # 训练阶段返回一致性特征
            outputs = self.model(imgs, return_aux=True)

            obj_logits, box_reg, enhanced_img, cls_logits, original_features, enhanced_features = \
                self._unpack_outputs(outputs)

            total_loss, logs = self.criterion(
                obj_logits=obj_logits,
                box_reg=box_reg,
                enh_pred=enhanced_img,
                targets=batch_targets,
                images=imgs,
                original_features=original_features,
                enhanced_features=enhanced_features,
                cls_logits=cls_logits
            )

            total_loss.backward()
            self.optimizer.step()

            running_total += logs.get('total', float(total_loss.item()))
            running_det += logs.get('detection', 0.0)
            running_enh += logs.get('enhancement', 0.0)
            running_consistency += logs.get('consistency', 0.0)

            if (i + 1) % log_interval == 0:
                elapsed = time.time() - start_time
                avg_total = running_total / (i + 1)
                avg_det = running_det / (i + 1)
                avg_enh = running_enh / (i + 1)
                avg_consistency = running_consistency / (i + 1)
                current_lr = self.optimizer.param_groups[0]['lr']
                print(
                    f"Epoch {epoch} Iter {i+1}/{len(dataloader)} - "
                    f"Total: {avg_total:.4f} | Det: {avg_det:.4f} | "
                    f"Enh: {avg_enh:.4f} | Cons: {avg_consistency:.4f} | "
                    f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s"
                )

        # 记录epoch平均损失
        epoch_total = running_total / max(len(dataloader), 1)
        epoch_det = running_det / max(len(dataloader), 1)
        epoch_enh = running_enh / max(len(dataloader), 1)
        epoch_consistency = running_consistency / max(len(dataloader), 1)

        self.history['train_total_loss'].append(epoch_total)
        self.history['train_det_loss'].append(epoch_det)
        self.history['train_enh_loss'].append(epoch_enh)
        self.history['train_consistency_loss'].append(epoch_consistency)

        current_lr = self.optimizer.param_groups[0]['lr']
        self.history['learning_rates'].append(current_lr)

        return {
            'epoch_total_loss': round(float(epoch_total), 6),
            'epoch_det_loss': round(float(epoch_det), 6),
            'epoch_enh_loss': round(float(epoch_enh), 6),
            'epoch_consistency_loss': round(float(epoch_consistency), 6),
            'learning_rate': round(float(current_lr), 8)
        }

    def validate_epoch(self, val_dataloader, epoch: int):
        """验证epoch"""
        self.model.eval()
        running_total, running_det, running_enh, running_consistency = 0.0, 0.0, 0.0, 0.0

        with torch.no_grad():
            for imgs, det_targets, enh_targets in val_dataloader:
                imgs = imgs.to(self.device)
                batch_targets = self._prepare_batch_targets(det_targets, enh_targets)

                # 如果希望验证不计算一致性损失，可改为 return_aux=False
                outputs = self.model(imgs, return_aux=True)

                obj_logits, box_reg, enhanced_img, cls_logits, original_features, enhanced_features = \
                    self._unpack_outputs(outputs)

                total_loss, logs = self.criterion(
                    obj_logits=obj_logits,
                    box_reg=box_reg,
                    enh_pred=enhanced_img,
                    targets=batch_targets,
                    images=imgs,
                    original_features=original_features,
                    enhanced_features=enhanced_features,
                    cls_logits=cls_logits
                )

                running_total += logs.get('total', float(total_loss.item()))
                running_det += logs.get('detection', 0.0)
                running_enh += logs.get('enhancement', 0.0)
                running_consistency += logs.get('consistency', 0.0)

        epoch_total = running_total / max(len(val_dataloader), 1)
        epoch_det = running_det / max(len(val_dataloader), 1)
        epoch_enh = running_enh / max(len(val_dataloader), 1)
        epoch_consistency = running_consistency / max(len(val_dataloader), 1)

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