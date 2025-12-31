import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict
import torch.nn.functional as F

from configs.detection_config import Config
from algorigm.dataset_loader.TrashCan_loader import get_data_loaders
from algorigm.models.Multitask_model.multi_task_model import create_multi_task_model
from algorigm.utils.multitask_utils import save_multi_task_model,AverageMeter, compute_mAP,save_multi_task_loss_plot

class MultiTaskTrainer:
    """多任务训练器类"""
    
    def __init__(self, use_simple_enhancement=True, debug_mode=False,
                 pretrained_enhancement_path=None):
        self.config = Config
        self.debug_mode = debug_mode

        # 保存预训练路径，稍后使用
        self.pretrained_enhancement_path = pretrained_enhancement_path
        
        if debug_mode:
            print("⚠️ 调试模式启用")
        
        # 获取数据加载器
        self.train_loader, self.val_loader = get_data_loaders(debug_mode=debug_mode)
        
        # 创建多任务模型（关键修改：传入预训练权重路径）
        print("\n创建多任务模型...")
        # 创建模型（可能加载了预训练权重）
        self.model = create_multi_task_model(
            use_simple_enhancement=Config.USE_SIMPLE_ENHANCEMENT_HEAD,
            pretrained_enhancement_path=pretrained_enhancement_path
        )
        
        # 初始冻结状态由配置决定
        if Config.FREEZE_ENHANCEMENT_AT_START:
            self.model.set_freeze_enhancement(True)
            print("🔒 增强头初始状态：冻结")
        else:
            print("🔓 增强头初始状态：未冻结")
        self.model.to(self.config.DEVICE)
        
        # 打印模型摘要
        self.model.print_model_summary()
        
        # 获取参数分组
        param_groups = self.model.get_parameter_groups()
        
        # 创建优化器 - 使用差异化学习率
        params = []
        
        # 检测部分：正常学习率
        if param_groups['detector']:
            params.append({
                'params': param_groups['detector'],
                'lr': self.config.LEARNING_RATE,
                'name': 'detector'
            })
        
        # 增强部分：差异化学习率
        if param_groups['enhancement']:
            enhancement_lr = self.config.LEARNING_RATE * self.config.ENHANCEMENT_LR_MULTIPLIER
            params.append({
                'params': param_groups['enhancement'],
                'lr': enhancement_lr,
                'name': 'enhancement'
            })
        
        self.optimizer = optim.SGD(
            params,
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
        self.enhancement_weights_history = []

        # 添加学习率记录
        self.learning_rate_history = {
            'detector': [],
            'enhancement': [],
            'avg': []  # 平均学习率
        }
        
        # 添加训练历史详细记录
        self.training_history = {
            'epoch': [],
            'phase': [],  # 训练阶段
            'detector_lr': [],
            'enhancement_lr': []
        }
        
        # 训练阶段控制
        self.current_phase = 'joint'
        self.freeze_enhancement_at_start = Config.FREEZE_ENHANCEMENT_AT_START
        self.detector_only_epochs = Config.DETECTOR_ONLY_EPOCHS
        
        # 最佳mAP
        self.best_mAP = 0.0
        
        # 打印优化器信息
        print("\n优化器参数分组:")
        for i, group in enumerate(self.optimizer.param_groups):
            print(f"  组 {i+1} ({group.get('name', 'unknown')}): lr={group['lr']:.6f}, 参数数={len(group['params'])}")
    
    def set_training_phase(self, phase):
        """设置训练阶段"""
        self.current_phase = phase
        
        if phase == 'detector_only':
            # 只训练检测部分，冻结增强头
            print("切换到检测专用训练阶段")
            self.model.set_freeze_enhancement(True)
            
            # 优化器调整：只优化检测部分
            for param_group in self.optimizer.param_groups:
                if param_group.get('name') == 'enhancement':
                    param_group['lr'] = 0.0  # 停止学习
                elif param_group.get('name') == 'detector':
                    param_group['lr'] = self.config.LEARNING_RATE
        
        elif phase == 'joint':
            # 联合训练
            print("切换到联合训练阶段")
            self.model.set_freeze_enhancement(False)
            
            # 恢复差异化学习率
            for param_group in self.optimizer.param_groups:
                if param_group.get('name') == 'enhancement':
                    param_group['lr'] = self.config.LEARNING_RATE * 0.01
                elif param_group.get('name') == 'detector':
                    param_group['lr'] = self.config.LEARNING_RATE
    
    def train_epoch(self, epoch, phase='joint'):
        """训练一个epoch"""
        torch.cuda.empty_cache()  # 清空缓存
        self.model.train()
        detector_lr = None
        enhancement_lr = None
        
        # 设置训练阶段
        if phase == 'detector_only':
            self.model.set_freeze_enhancement(True)
        else:
            self.model.set_freeze_enhancement(False)
        
        # 进度条
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.NUM_EPOCHS} [{phase}]')
        
        # 初始化累计损失
        total_loss_accum = 0.0
        detection_loss_accum = 0.0
        enhancement_loss_accum = 0.0
        pixel_loss_accum = 0.0
        perceptual_loss_accum = 0.0
        loss_classifier_accum = 0.0
        loss_box_reg_accum = 0.0
        loss_objectness_accum = 0.0
        loss_rpn_box_reg_accum = 0.0
        batch_count = 0
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # 重要：每个batch前清空特征
            self.model.clear_features()
            
            # 过滤空标注
            valid_indices = []
            for i, target in enumerate(targets):
                if len(target['boxes']) > 0:
                    valid_indices.append(i)
            
            if len(valid_indices) == 0:
                continue
            
            # 只保留有标注的样本
            images = [images[i] for i in valid_indices]
            targets = [targets[i] for i in valid_indices]
            
            # 移动到设备
            images = [img.to(self.config.DEVICE) for img in images]
            targets = [{k: v.to(self.config.DEVICE) for k, v in t.items()} for t in targets]
            
            # 生成增强目标（仅在联合训练阶段）
            if phase == 'joint' and not self.model.freeze_enhancement:
                enhancement_targets = self.model.generate_enhancement_targets(images)
            else:
                enhancement_targets = None
            
            # 前向传播（注意：hook会自动捕获特征）
            loss_dict = self.model(images, targets, enhancement_targets)
            
            # 计算总损失
            total_loss = loss_dict['total_loss']
            
            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()

            # 在清理前提取损失值
            batch_total_loss = loss_dict['total_loss'].item()
            batch_detection_loss = loss_dict['detection_loss'].item()
            batch_enhancement_loss = loss_dict['enhancement_loss'].item()
            
            # 累加损失
            total_loss_accum += batch_total_loss
            detection_loss_accum += batch_detection_loss
            enhancement_loss_accum += batch_enhancement_loss
            
            # 记录其他损失分量
            if 'pixel_loss' in loss_dict:
                pixel_loss_accum += loss_dict['pixel_loss'].item()
            if 'perceptual_loss' in loss_dict:
                perceptual_loss_accum += loss_dict['perceptual_loss'].item()
            
            batch_loss_classifier = loss_dict.get('loss_classifier', torch.tensor(0.0)).item()
            batch_loss_box_reg = loss_dict.get('loss_box_reg', torch.tensor(0.0)).item()
            batch_loss_objectness = loss_dict.get('loss_objectness', torch.tensor(0.0)).item()
            batch_loss_rpn_box_reg = loss_dict.get('loss_rpn_box_reg', torch.tensor(0.0)).item()
            
            loss_classifier_accum += batch_loss_classifier
            loss_box_reg_accum += batch_loss_box_reg
            loss_objectness_accum += batch_loss_objectness
            loss_rpn_box_reg_accum += batch_loss_rpn_box_reg
            
            batch_count += 1
            
            # 清理无用变量，释放显存
            loss_dict.clear()
            if 'enhanced_images' in locals():
                del enhanced_images
            del images, targets
            torch.cuda.empty_cache()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            
            self.optimizer.step()
            
            # 更新进度条（使用当前batch的损失）
            pbar.set_postfix({
                'total': f"{batch_total_loss:.4f}",
                'det': f"{batch_detection_loss:.4f}",
                'enh': f"{batch_enhancement_loss:.4f}",
                'phase': phase
            })
        
        # 计算平均损失
        if batch_count > 0:
            avg_total_loss = total_loss_accum / batch_count
            avg_detection_loss = detection_loss_accum / batch_count
            avg_enhancement_loss = enhancement_loss_accum / batch_count
            avg_pixel_loss = pixel_loss_accum / batch_count if pixel_loss_accum > 0 else 0
            avg_perceptual_loss = perceptual_loss_accum / batch_count if perceptual_loss_accum > 0 else 0
            avg_loss_classifier = loss_classifier_accum / batch_count
            avg_loss_box_reg = loss_box_reg_accum / batch_count
            avg_loss_objectness = loss_objectness_accum / batch_count
            avg_loss_rpn_box_reg = loss_rpn_box_reg_accum / batch_count
        else:
            # 如果没有有效的batch，使用默认值
            avg_total_loss = 0.0
            avg_detection_loss = 0.0
            avg_enhancement_loss = 0.0
            avg_pixel_loss = 0.0
            avg_perceptual_loss = 0.0
            avg_loss_classifier = 0.0
            avg_loss_box_reg = 0.0
            avg_loss_objectness = 0.0
            avg_loss_rpn_box_reg = 0.0
        
        # 记录损失 - 使用平均损失
        self.train_losses['total'].append(avg_total_loss)
        self.train_losses['detection'].append(avg_detection_loss)
        self.train_losses['enhancement'].append(avg_enhancement_loss)
        
        # 记录像素损失和感知损失（如果存在）
        if avg_pixel_loss > 0:
            self.train_losses['pixel_loss'].append(avg_pixel_loss)
        if avg_perceptual_loss > 0:
            self.train_losses['perceptual_loss'].append(avg_perceptual_loss)
        
        # 其他检测损失分量
        self.train_losses['loss_classifier'].append(avg_loss_classifier)
        self.train_losses['loss_box_reg'].append(avg_loss_box_reg)    
        self.train_losses['loss_objectness'].append(avg_loss_objectness)
        self.train_losses['loss_rpn_box_reg'].append(avg_loss_rpn_box_reg)
        
        self.enhancement_weights_history.append(Config.ENHANCEMENT_LOSS_WEIGHT)

        # 获取学习率
        for param_group in self.optimizer.param_groups:
            if param_group.get('name') == 'detector':
                detector_lr = param_group['lr']
            elif param_group.get('name') == 'enhancement':
                enhancement_lr = param_group['lr']
        
        # 记录学习率
        if detector_lr is not None:
            self.learning_rate_history['detector'].append(detector_lr)
        if enhancement_lr is not None:
            self.learning_rate_history['enhancement'].append(enhancement_lr)
        
        # 记录平均学习率
        current_lrs = [group['lr'] for group in self.optimizer.param_groups]
        avg_lr = sum(current_lrs) / len(current_lrs) if current_lrs else 0
        self.learning_rate_history['avg'].append(avg_lr)

        # 记录训练历史
        self.training_history['epoch'].append(epoch)
        self.training_history['phase'].append(phase)
        self.training_history['detector_lr'].append(detector_lr if detector_lr else 0)
        self.training_history['enhancement_lr'].append(enhancement_lr if enhancement_lr else 0)
        
        # 创建返回的loss_dict
        return_loss_dict = {
            'total_loss': torch.tensor(avg_total_loss),
            'detection_loss': torch.tensor(avg_detection_loss),
            'enhancement_loss': torch.tensor(avg_enhancement_loss),
            'loss_classifier': torch.tensor(avg_loss_classifier),
            'loss_box_reg': torch.tensor(avg_loss_box_reg),
            'loss_objectness': torch.tensor(avg_loss_objectness),
            'loss_rpn_box_reg': torch.tensor(avg_loss_rpn_box_reg)
        }
        
        if avg_pixel_loss > 0:
            return_loss_dict['pixel_loss'] = torch.tensor(avg_pixel_loss)
        if avg_perceptual_loss > 0:
            return_loss_dict['perceptual_loss'] = torch.tensor(avg_perceptual_loss)
        
        return avg_total_loss, return_loss_dict
    
    def print_lr_info(self, epoch):
        """打印学习率信息"""
        print(f"\n学习率信息 (Epoch {epoch+1}):")
        for i, group in enumerate(self.optimizer.param_groups):
            name = group.get('name', f'group_{i}')
            lr = group['lr']
            params_count = sum(p.numel() for p in group['params'])
            print(f"  {name}: lr={lr:.6f}, 参数数={params_count:,}")
    
    @torch.no_grad()
    def validate(self, epoch):
        """验证模型（只评估检测性能）"""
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
            
            # 前向传播获取检测结果（注意：不返回增强图像）
            self.model.set_return_enhanced(False)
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
        print(f"验证结果 - Epoch {epoch+1} (阶段: {self.current_phase})")
        print(f"{'='*60}")
        print(f"处理的有效样本数: {len(all_predictions)}")
        print(f"mAP @ 0.5: {mAP:.4f}")
        
        # 检查是否是最佳模型
        is_best = mAP > self.best_mAP
        if is_best:
            self.best_mAP = mAP
            print(f"\n🎉 新的最佳mAP: {mAP:.4f}")
        
        print(f"{'='*60}")
        
        return mAP, is_best
    
    def train(self):
        """完整训练流程"""
        print("开始多任务训练...")
        start_time = time.time()
        
        # 训练阶段策略
        if self.freeze_enhancement_at_start:
            # 第一阶段：只训练检测部分
            print("\n" + "="*60)
            print(f"第一阶段：检测专用训练（{self.detector_only_epochs}个epoch）")
            print("="*60)
            
            for epoch in range(self.detector_only_epochs):
                print(f"\n检测专用训练 Epoch {epoch+1}/{self.detector_only_epochs}")
                total_loss, loss_dict = self.train_epoch(epoch, phase='detector_only')
                mAP, is_best = self.validate(epoch)  # 接收 is_best 返回值
                
                # 更新学习率
                self.scheduler.step()
                
                # 保存检查点
                save_multi_task_model(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    total_loss=total_loss,
                    detection_loss=loss_dict.get('detection_loss', torch.tensor(0.0)).item(),
                    enhancement_loss=loss_dict.get('enhancement_loss', torch.tensor(0.0)).item(),
                    mAP=mAP,
                    is_best=is_best,
                    is_latest=(epoch == self.detector_only_epochs - 1)  # 修改这里
                )
        
        # 第二阶段：联合训练
        print("\n" + "="*60)
        print("第二阶段：联合训练")
        print("="*60)
        
        start_epoch = self.detector_only_epochs if self.freeze_enhancement_at_start else 0
        
        for epoch in range(start_epoch, self.config.NUM_EPOCHS):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config.NUM_EPOCHS} (联合训练)")
            print(f"{'='*60}")
            
            # 训练
            train_loss, loss_dict = self.train_epoch(epoch, phase='joint')  # 添加 loss_dict
            
            # 验证
            mAP, is_best = self.validate(epoch)
            
            # 更新学习率
            self.scheduler.step()
            
            # 打印学习率
            print(f"\n学习率:")
            for i, group in enumerate(self.optimizer.param_groups):
                print(f"  组 {i+1} ({group.get('name', 'unknown')}): {group['lr']:.6f}")
            
            # 保存模型检查点
            save_multi_task_model(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                total_loss=train_loss,
                detection_loss=loss_dict.get('detection_loss', torch.tensor(0.0)).item(),
                enhancement_loss=loss_dict.get('enhancement_loss', torch.tensor(0.0)).item(),
                mAP=mAP,
                is_best=is_best,
                is_latest=(epoch == self.config.NUM_EPOCHS - 1)
            )
            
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
        print(f"增强算法: {Config.ENHANCEMENT_METHOD}")
        print(f"{'='*60}")
        
        # 保存损失曲线   
        save_multi_task_loss_plot(
            self.train_losses, 
            self.val_mAP_scores,
            self.learning_rate_history,  # 新增
            self.enhancement_weights_history,
            save_path=f"multi_task_{Config.ENHANCEMENT_METHOD}_analysis.png"
        )
        
        return self.best_mAP


def main():
    """主函数"""
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    print("=" * 60)
    print("多任务Faster R-CNN训练")
    print("=" * 60)
    
    # 创建训练器并开始训练
    trainer = MultiTaskTrainer(use_simple_enhancement=True, debug_mode=True)  # 使用简易增强头进行快速实验
    best_mAP = trainer.train()
    
    print(f"\n训练完成，最佳模型已保存到: {Config.BEST_MODEL_PATH}")
    print(f"最终最佳mAP: {best_mAP:.4f}")


if __name__ == "__main__":
    main()