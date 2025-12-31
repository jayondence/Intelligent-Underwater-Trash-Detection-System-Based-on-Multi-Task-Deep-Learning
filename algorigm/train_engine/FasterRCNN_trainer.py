import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR
import numpy as np
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict

from configs.detection_config import Config
from algorigm.dataset_loader.TrashCan_loader import get_data_loaders
from algorigm.models.FasterRCNN.Original_FasterRCNN import create_faster_rcnn_model, save_model
from algorigm.utils.FasterRCNN_utils import AverageMeter, save_loss_plot, compute_mAP


class Trainer:
    """训练器类"""
    
    def __init__(self):
        self.config = Config
        self.config.print_config()
        
        # 获取数据加载器
        self.train_loader, self.val_loader = get_data_loaders()
        
        # 创建模型
        self.model = create_faster_rcnn_model(pretrained=True)
        self.model.to(self.config.DEVICE)
        
        # 优化器
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.SGD(
            params,
            lr=self.config.LEARNING_RATE,
            momentum=self.config.MOMENTUM,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.NUM_EPOCHS,
            eta_min=1e-6
        )
        
        # 损失记录
        self.train_losses = defaultdict(list)
        self.val_mAP_scores = []
        
        # 最佳mAP
        self.best_mAP = 0.0
        
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        
        # 记录损失
        losses_meter = AverageMeter()
        loss_classifier_meter = AverageMeter()
        loss_box_reg_meter = AverageMeter()
        loss_objectness_meter = AverageMeter()
        loss_rpn_box_reg_meter = AverageMeter()
        
        # 进度条
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.NUM_EPOCHS}')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # 过滤空标注
            valid_indices = []
            for i, target in enumerate(targets):
                if len(target['boxes']) > 0:
                    valid_indices.append(i)
            
            if len(valid_indices) == 0:
                # 跳过全是空标注的批次
                continue
            
            # 只保留有标注的样本
            images = [images[i] for i in valid_indices]
            targets = [targets[i] for i in valid_indices]
            
            # 移动到设备
            images = [img.to(self.config.DEVICE) for img in images]
            targets = [{k: v.to(self.config.DEVICE) for k, v in t.items()} for t in targets]
            
            # 前向传播（训练模式，返回损失字典）
            loss_dict = self.model(images, targets)
            
            # 计算总损失
            losses = sum(loss for loss in loss_dict.values())
            
            # 记录各个损失分量
            loss_classifier_meter.update(loss_dict['loss_classifier'].item(), len(images))
            loss_box_reg_meter.update(loss_dict['loss_box_reg'].item(), len(images))
            loss_objectness_meter.update(loss_dict['loss_objectness'].item(), len(images))
            loss_rpn_box_reg_meter.update(loss_dict['loss_rpn_box_reg'].item(), len(images))
            
            # 反向传播
            self.optimizer.zero_grad()
            losses.backward()
            self.optimizer.step()
            
            # 记录总损失
            losses_meter.update(losses.item(), len(images))
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{losses_meter.avg:.4f}',
                'cls': f'{loss_classifier_meter.avg:.4f}',
                'box': f'{loss_box_reg_meter.avg:.4f}'
            })
        
        # 保存损失
        self.train_losses['total'].append(losses_meter.avg)
        self.train_losses['classifier'].append(loss_classifier_meter.avg)
        self.train_losses['box_reg'].append(loss_box_reg_meter.avg)
        self.train_losses['objectness'].append(loss_objectness_meter.avg)
        self.train_losses['rpn_box_reg'].append(loss_rpn_box_reg_meter.avg)
        
        return losses_meter.avg
    
    @torch.no_grad()
    def validate(self, epoch):
        """验证模型"""
        self.model.eval()
        
        # 存储所有预测用于mAP计算
        all_predictions = []
        all_targets = []
        
        pbar = tqdm(self.val_loader, desc=f'验证 Epoch {epoch+1}')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # 过滤空标注
            valid_indices = []
            for i, target in enumerate(targets):
                if len(target['boxes']) > 0:
                    valid_indices.append(i)
            
            if len(valid_indices) == 0:
                continue
            
            # 只处理有标注的样本
            images = [images[i] for i in valid_indices]
            batch_targets = [targets[i] for i in valid_indices]
            
            # 移动到设备
            images = [img.to(self.config.DEVICE) for img in images]
            
            # 前向传播获取预测结果（评估模式，返回预测列表）
            outputs = self.model(images)
            
            # 收集结果
            for i, (output, target) in enumerate(zip(outputs, batch_targets)):
                # 获取预测
                pred_boxes = output['boxes'].cpu().numpy()
                pred_scores = output['scores'].cpu().numpy()
                pred_labels = output['labels'].cpu().numpy()
                
                # 获取真实标注
                gt_boxes = target['boxes'].cpu().numpy()
                gt_labels = target['labels'].cpu().numpy()
                
                all_predictions.append({
                    'boxes': pred_boxes,
                    'scores': pred_scores,
                    'labels': pred_labels
                })
                all_targets.append({
                    'boxes': gt_boxes,
                    'labels': gt_labels
                })
            
            pbar.set_postfix({
                'batch': batch_idx + 1,
                'total': len(all_predictions)
            })
        
        # 计算mAP
        if len(all_predictions) > 0:
            mAP, ap_per_class = compute_mAP(
                all_predictions, all_targets, 
                self.config.CLASS_NAMES,
                iou_threshold=0.5
            )
        else:
            mAP = 0.0
            ap_per_class = np.zeros(len(self.config.CLASS_NAMES))
            print("警告: 没有有效的预测结果")
        
        # 记录结果
        self.val_mAP_scores.append(mAP)
        
        # 打印结果
        print(f"\n{'='*60}")
        print(f"验证结果 - Epoch {epoch+1}")
        print(f"{'='*60}")
        print(f"处理的有效样本数: {len(all_predictions)}")
        print(f"mAP @ 0.5: {mAP:.4f}")
        
        print("\n每个类别的AP (@0.5 IoU):")
        for i, ap in enumerate(ap_per_class[1:], start=1):  # 跳过背景类
            if i < len(self.config.CLASS_NAMES) and ap > 0:
                class_name = self.config.CLASS_NAMES[i]
                print(f"  {class_name:25s}: {ap:.4f}")
        
        # 检查是否是最佳模型
        is_best = mAP > self.best_mAP
        if is_best:
            self.best_mAP = mAP
            print(f"\n🎉 新的最佳mAP: {mAP:.4f}")
        
        print(f"{'='*60}")
        
        return mAP, is_best  # 不再返回损失
    
    def train(self):
        """完整训练流程"""
        print("开始训练...")
        start_time = time.time()
        
        for epoch in range(self.config.NUM_EPOCHS):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
            print(f"{'='*60}")
            
            # 训练
            train_loss = self.train_epoch(epoch)
            
            # 验证
            mAP, is_best = self.validate(epoch)
            
            # 更新学习率
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"当前学习率: {current_lr:.6f}")
            
            # 保存模型检查点
            save_model(self.model, self.optimizer, epoch, train_loss, mAP, is_best)
            
            # 打印epoch总结
            print(f"\nEpoch {epoch+1} 总结:")
            print(f"  训练损失: {train_loss:.4f}")
            print(f"  验证mAP: {mAP:.4f}")
            print(f"  最佳mAP: {self.best_mAP:.4f}")
        
        # 训练完成
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"训练完成!")
        print(f"总训练时间: {total_time/60:.2f} 分钟")
        print(f"最佳mAP: {self.best_mAP:.4f}")
        print(f"{'='*60}")
        
        # 保存损失曲线
        # 注意：val_losses现在是空的，我们只保存训练损失
        save_loss_plot(self.train_losses, {}, self.val_mAP_scores)
        
        return self.best_mAP


def main():
    """主函数"""
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 创建训练器并开始训练
    trainer = Trainer()
    best_mAP = trainer.train()
    
    print(f"\n训练完成，最佳模型已保存到: {Config.BEST_MODEL_PATH}")
    print(f"最终最佳mAP: {best_mAP:.4f}")


if __name__ == "__main__":
    main()