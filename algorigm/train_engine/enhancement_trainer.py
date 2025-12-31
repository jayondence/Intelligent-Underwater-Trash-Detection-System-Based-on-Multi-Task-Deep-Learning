
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
import numpy as np
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

from configs.enhancement_config import EnhancementConfig
from algorigm.dataset_loader.UIEB_loader import get_enhancement_dataloaders
from algorigm.models.Pretrain_enhancement_model.independent_enhancement_model import create_enhancement_model


# 在 enhancement_trainer.py 的 __init__ 方法中增加配置检查

class EnhancementTrainer:
    """Enhancement Head Trainer (Option C: Frozen ResNet-FPN)"""
    
    def __init__(self):
        self.config = EnhancementConfig
        self.config.setup_dirs()
        self.config.print_config()
        
        # 获取数据加载器
        self.train_loader, self.val_loader = get_enhancement_dataloaders()
        
        # 创建模型前打印高清旁路配置
        print("\n" + "=" * 60)
        print("高清旁路配置验证")
        print("=" * 60)
        
        hr_config = EnhancementConfig.get_hr_bypass_config()
        print(f"启用高清旁路: {hr_config['use_hr_bypass']}")
        if hr_config['use_hr_bypass']:
            print(f"旁路分辨率: {hr_config['resolution']}")
            print(f"旁路通道数: {hr_config['channels']}")
        
        print("=" * 60)
        print("\n")
        
        # 创建模型
        print("Creating enhancement model...")
        self.model = create_enhancement_model()
        self.model.to(self.config.DEVICE)
        
        # 打印模型信息
        self._print_model_info()
        
        # 优化器
        trainable_params = self.model.get_trainable_parameters()
        self.optimizer = optim.AdamW(
            trainable_params,
            lr=self.config.LEARNING_RATE,
            weight_decay=self.config.WEIGHT_DECAY
        )
        
        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.NUM_EPOCHS,
            eta_min=1e-6
        )
        
        # 训练记录
        self.train_losses = []
        self.val_losses = []
        self.train_pixel_losses = []
        self.val_pixel_losses = []
        self.train_perceptual_losses = []
        self.val_perceptual_losses = []
        self.train_gradient_losses = []
        self.val_gradient_losses = []
        self.learning_rates = []
        
        # 早停控制
        self.best_val_loss = float('inf')
        self.early_stopping_counter = 0
        
        print("✅ 增强头训练器初始化完成")
    
    def _print_model_info(self):
        """打印模型详细信息"""
        print("\n" + "=" * 60)
        print("模型架构信息")
        print("=" * 60)
        
        # 检查高清旁路
        if hasattr(self.model, 'use_hr_bypass'):
            print(f"模型使用高清旁路: {self.model.use_hr_bypass}")
            if self.model.use_hr_bypass and hasattr(self.model, 'hr_bypass'):
                hr_params = sum(p.numel() for p in self.model.hr_bypass.parameters())
                print(f"高清旁路参数量: {hr_params:,}")
        
        # 检查损失函数
        if hasattr(self.model, 'enhancement_loss') and self.model.enhancement_loss is not None:
            print("✅ 增强损失函数已启用")
            if hasattr(self.model.enhancement_loss, 'use_perceptual_loss'):
                print(f"  感知损失: {self.model.enhancement_loss.use_perceptual_loss}")
            if hasattr(self.model.enhancement_loss, 'use_gradient_loss'):
                print(f"  梯度损失: {self.model.enhancement_loss.use_gradient_loss}")
        else:
            print("ℹ️ 使用基础L1损失函数")
        
        print("=" * 60)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        
        epoch_loss = 0
        epoch_pixel_loss = 0
        epoch_perceptual_loss = 0
        epoch_gradient_loss = 0  # 新增：梯度损失
        
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f'Train Epoch {epoch+1}/{self.config.NUM_EPOCHS}')
        
        for batch_idx, (raw_images, reference_images) in enumerate(pbar):
            # Move to device
            raw_images = raw_images.to(self.config.DEVICE)
            reference_images = reference_images.to(self.config.DEVICE)
            
            # Forward pass
            enhanced_images = self.model(raw_images)
            
            # Compute loss
            loss, loss_dict = self.model.compute_loss(
                enhanced_images, 
                reference_images
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Record loss - 关键修复：正确处理不同类型的值
            epoch_loss += loss.item()
            
            # 处理 pixel_loss
            pixel_loss_value = loss_dict.get('pixel_loss', 0)
            if isinstance(pixel_loss_value, torch.Tensor):
                epoch_pixel_loss += pixel_loss_value.item()
            else:
                epoch_pixel_loss += float(pixel_loss_value)
            
            # 处理 perceptual_loss
            perceptual_loss_value = loss_dict.get('perceptual_loss', 0)
            if isinstance(perceptual_loss_value, torch.Tensor):
                epoch_perceptual_loss += perceptual_loss_value.item()
            else:
                epoch_perceptual_loss += float(perceptual_loss_value)
            
            # 处理 gradient_loss - 新增
            gradient_loss_value = loss_dict.get('gradient_loss', 0)
            if isinstance(gradient_loss_value, torch.Tensor):
                epoch_gradient_loss += gradient_loss_value.item()
            else:
                epoch_gradient_loss += float(gradient_loss_value)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.6f}',
                'pixel': f'{pixel_loss_value.item() if isinstance(pixel_loss_value, torch.Tensor) else pixel_loss_value:.6f}',
                'perceptual': f'{perceptual_loss_value.item() if isinstance(perceptual_loss_value, torch.Tensor) else perceptual_loss_value:.6f}',
                'gradient': f'{gradient_loss_value.item() if isinstance(gradient_loss_value, torch.Tensor) else gradient_loss_value:.6f}',
                'avg_loss': f'{epoch_loss/(batch_idx+1):.6f}'
            })
        
        # 计算平均损失
        avg_train_loss = epoch_loss / num_batches
        avg_pixel_loss = epoch_pixel_loss / num_batches
        avg_perceptual_loss = epoch_perceptual_loss / num_batches
        avg_gradient_loss = epoch_gradient_loss / num_batches
        
        # 记录损失
        self.train_losses.append(avg_train_loss)
        self.train_pixel_losses.append(avg_pixel_loss)
        
        if not hasattr(self, 'train_perceptual_losses'):
            self.train_perceptual_losses = []
        self.train_perceptual_losses.append(avg_perceptual_loss)
        
        # 新增：记录梯度损失
        if not hasattr(self, 'train_gradient_losses'):
            self.train_gradient_losses = []
        self.train_gradient_losses.append(avg_gradient_loss)
        
        return avg_train_loss, avg_pixel_loss, avg_perceptual_loss, avg_gradient_loss  # 返回4个值

    @torch.no_grad()
    def validate(self, epoch):
        """Validate model"""
        self.model.eval()
        
        val_loss = 0
        val_pixel_loss = 0
        val_perceptual_loss = 0
        val_gradient_loss = 0  # 新增：梯度损失
        
        num_batches = len(self.val_loader)
        
        # Store some examples for visualization
        example_results = []
        
        pbar = tqdm(self.val_loader, desc=f'Validate Epoch {epoch+1}')
        
        for batch_idx, (raw_images, reference_images) in enumerate(pbar):
            # Move to device
            raw_images = raw_images.to(self.config.DEVICE)
            reference_images = reference_images.to(self.config.DEVICE)
            
            # Forward pass
            enhanced_images = self.model(raw_images)
            
            # Compute loss
            loss, loss_dict = self.model.compute_loss(
                enhanced_images, 
                reference_images
            )
            
            val_loss += loss.item()
            
            # 处理 pixel_loss
            pixel_loss_value = loss_dict.get('pixel_loss', 0)
            if isinstance(pixel_loss_value, torch.Tensor):
                val_pixel_loss += pixel_loss_value.item()
            else:
                val_pixel_loss += float(pixel_loss_value)
            
            # 处理 perceptual_loss
            perceptual_loss_value = loss_dict.get('perceptual_loss', 0)
            if isinstance(perceptual_loss_value, torch.Tensor):
                val_perceptual_loss += perceptual_loss_value.item()
            else:
                val_perceptual_loss += float(perceptual_loss_value)
            
            # 处理 gradient_loss - 新增
            gradient_loss_value = loss_dict.get('gradient_loss', 0)
            if isinstance(gradient_loss_value, torch.Tensor):
                val_gradient_loss += gradient_loss_value.item()
            else:
                val_gradient_loss += float(gradient_loss_value)
            
            # Save examples from first batch
            if batch_idx == 0 and len(example_results) < 3:
                # 原有的可视化代码保持不变
                if self.config.NORMALIZE:
                    raw_denorm = self.model.denormalize(raw_images[:3])
                    reference_denorm = self.model.denormalize(reference_images[:3])
                else:
                    raw_denorm = raw_images[:3]
                    reference_denorm = reference_images[:3]
                
                enhanced_denorm = enhanced_images[:3]
                
                for i in range(min(3, raw_images.shape[0])):
                    example_results.append({
                        'raw': raw_denorm[i].cpu(),
                        'enhanced': enhanced_denorm[i].cpu(),
                        'reference': reference_denorm[i].cpu()
                    })
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.6f}',
                'pixel': f'{pixel_loss_value.item() if isinstance(pixel_loss_value, torch.Tensor) else pixel_loss_value:.6f}',
                'perceptual': f'{perceptual_loss_value.item() if isinstance(perceptual_loss_value, torch.Tensor) else perceptual_loss_value:.6f}',
                'gradient': f'{gradient_loss_value.item() if isinstance(gradient_loss_value, torch.Tensor) else gradient_loss_value:.6f}'
            })
        
        avg_val_loss = val_loss / num_batches
        avg_val_pixel_loss = val_pixel_loss / num_batches
        avg_val_perceptual_loss = val_perceptual_loss / num_batches
        avg_val_gradient_loss = val_gradient_loss / num_batches
        
        self.val_losses.append(avg_val_loss)
        self.val_pixel_losses.append(avg_val_pixel_loss)
        
        if not hasattr(self, 'val_perceptual_losses'):
            self.val_perceptual_losses = []
        self.val_perceptual_losses.append(avg_val_perceptual_loss)
        
        if not hasattr(self, 'val_gradient_losses'):
            self.val_gradient_losses = []
        self.val_gradient_losses.append(avg_val_gradient_loss)
        
        # Update learning rate
        self.scheduler.step()
        current_lr = self.optimizer.param_groups[0]['lr']
        self.learning_rates.append(current_lr)
        
        # Check if this is the best model
        is_best = avg_val_loss < self.best_val_loss
        
        if is_best:
            self.best_val_loss = avg_val_loss
            self.early_stopping_counter = 0
            print(f"\n🎉 New best validation loss: {avg_val_loss:.6f}")
        else:
            self.early_stopping_counter += 1
            print(f"\nValidation loss not improved, early stopping counter: {self.early_stopping_counter}/{self.config.EARLY_STOPPING_PATIENCE}")
        
        return avg_val_loss, avg_val_pixel_loss, avg_val_perceptual_loss, avg_val_gradient_loss, example_results, is_best  # 返回6个值
    
    def save_enhancement_head_weights(self, epoch, val_loss, is_best=False):
        """保存增强模块权重（包含高清旁路）"""
        checkpoint = {
            'epoch': epoch,
            'val_loss': val_loss,
            'enhancement_head_state_dict': self.model.enhancement_head.state_dict(),
            'adapter_state_dict': self.model.feature_adapter.state_dict(),
        }
        
        # 添加高清旁路权重（如果模型有此模块）
        if hasattr(self.model, 'use_hr_bypass') and self.model.use_hr_bypass:
            checkpoint['hr_bypass'] = self.model.hr_bypass.state_dict()
            checkpoint['resolution_fusion'] = self.model.resolution_fusion.state_dict()
            print(f"✅ 包含高清旁路权重: hr_bypass={checkpoint['hr_bypass'] is not None}, "
                f"resolution_fusion={checkpoint['resolution_fusion'] is not None}")
        
        # 保存配置信息
        checkpoint['config'] = {
            'use_hr_bypass': getattr(self.model, 'use_hr_bypass', False),
            'hr_channels': getattr(self.config, 'HR_BYPASS_CHANNELS', 32),
            'hr_resolution': getattr(self.config, 'HR_BYPASS_RESOLUTION', 'H/2'),
        }
        
        # Save regular enhancement head weights
        torch.save(checkpoint, self.config.ENHANCEMENT_HEAD_WEIGHTS_PATH)
        print(f"Enhancement head weights saved to: {self.config.ENHANCEMENT_HEAD_WEIGHTS_PATH}")
        
        # If it's the best model, save separately
        if is_best:
            torch.save(checkpoint, self.config.ENHANCEMENT_HEAD_BEST_WEIGHTS_PATH)
            print(f"🎉 Best enhancement head weights saved to: {self.config.ENHANCEMENT_HEAD_BEST_WEIGHTS_PATH}")
    
    def save_full_model(self, epoch, train_loss, val_loss, is_best=False):
        """Save complete model (including frozen backbone)"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': {
                'backbone_name': self.config.BACKBONE_NAME,
                'freeze_backbone': self.config.FREEZE_BACKBONE,
                'loss_type': self.config.LOSS_TYPE,
            }
        }
        
        # Save complete model
        torch.save(checkpoint, self.config.ENHANCEMENT_MODEL_PATH)
        print(f"Complete enhancement model saved to: {self.config.ENHANCEMENT_MODEL_PATH}")
        
        if is_best:
            torch.save(checkpoint, self.config.ENHANCEMENT_BEST_MODEL_PATH)
            print(f"🎉 Best complete enhancement model saved to: {self.config.ENHANCEMENT_BEST_MODEL_PATH}")
    
    def visualize_examples(self, examples, epoch, save_dir=None):
        """Visualize example results"""
        if save_dir is None:
            save_dir = self.config.ENHANCEMENT_SAVE_DIR
        
        n_examples = len(examples)
        fig, axes = plt.subplots(n_examples, 3, figsize=(12, 4*n_examples))
        
        if n_examples == 1:
            axes = axes.reshape(1, -1)
        
        for i, result in enumerate(examples):
            # Raw image
            axes[i, 0].imshow(result['raw'].permute(1, 2, 0).numpy())
            axes[i, 0].set_title(f"Raw Image {i+1}")
            axes[i, 0].axis('off')
            
            # Enhanced image
            axes[i, 1].imshow(result['enhanced'].permute(1, 2, 0).numpy())
            axes[i, 1].set_title(f"Enhanced {i+1}")
            axes[i, 1].axis('off')
            
            # Reference image
            axes[i, 2].imshow(result['reference'].permute(1, 2, 0).numpy())
            axes[i, 2].set_title(f"Reference {i+1}")
            axes[i, 2].axis('off')
        
        plt.suptitle(f"Enhancement Head Pre-training Results (Epoch {epoch+1})", fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save image
        save_path = os.path.join(save_dir, f"examples_epoch_{epoch+1:03d}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def train(self):
        """Complete training process - 增强版"""
        print("Starting enhancement head pre-training...")
        print("\n" + "=" * 60)
        print("特征维度验证")
        print("=" * 60)
        
        # 验证特征维度
        self._validate_feature_dimensions()
        
        start_time = time.time()
        
        for epoch in range(self.config.NUM_EPOCHS):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
            print(f"{'='*60}")
            
            # 在第一个epoch显示高清旁路信息
            if epoch == 0 and hasattr(self.model, 'use_hr_bypass') and self.model.use_hr_bypass:
                print(f"✅ 高清旁路激活中...")
            
            # 训练和验证（原有代码保持不变）
            train_loss, train_pixel_loss, train_perceptual_loss, train_gradient_loss = self.train_epoch(epoch)
            val_loss, val_pixel_loss, val_perceptual_loss, val_gradient_loss, examples, is_best = self.validate(epoch)
            
            # 保存权重
            self.save_enhancement_head_weights(epoch, val_loss, is_best)
            self.save_full_model(epoch, train_loss, val_loss, is_best)
            
            # 可视化
            example_save_path = self.visualize_examples(examples, epoch)
            
            # Epoch总结（更新显示高清旁路状态）
            print(f"\nEpoch {epoch+1} Summary:")
            summary_msg = f"  Train Loss: {train_loss:.6f} (Pixel: {train_pixel_loss:.6f}"
            if train_perceptual_loss > 0:
                summary_msg += f", Perceptual: {train_perceptual_loss:.6f}"
            if train_gradient_loss > 0:
                summary_msg += f", Gradient: {train_gradient_loss:.6f}"
            summary_msg += ")"
            print(summary_msg)
            
            # 早停检查
            if self.early_stopping_counter >= self.config.EARLY_STOPPING_PATIENCE:
                print(f"\n⚠️ 早停触发!")
                break
        
        # 训练完成
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print("增强头预训练完成!")
        
        # 最终模型信息
        self._print_final_model_info()
        
        print(f"总训练时间: {total_time/60:.2f} 分钟")
        print(f"最佳验证损失: {self.best_val_loss:.6f}")
        
        # 绘图
        self.plot_training_curves()
        
        return self.best_val_loss
    
    def _validate_feature_dimensions(self):
        """验证特征维度"""
        try:
            self.model.eval()
            with torch.no_grad():
                # 获取一个样本
                sample_batch, _ = next(iter(self.train_loader))
                sample = sample_batch[0:1].to(self.config.DEVICE)
                
                input_size = sample.shape[-2:]
                print(f"输入尺寸: {input_size}")
                
                # 前向传播获取中间特征
                if hasattr(self.model, 'use_hr_bypass') and self.model.use_hr_bypass:
                    # 高清旁路特征
                    hr_features = self.model.hr_bypass(sample)
                    print(f"高清旁路输出: {hr_features.shape}")
                    print(f"分辨率保持: {hr_features.shape[2]/input_size[0]*100:.1f}%")
                
                # ResNet特征
                x = self.model.conv1(sample)
                c1 = self.model.layer1(x)
                print(f"ResNet c1: {c1.shape}")
                print(f"c1分辨率: {c1.shape[2]/input_size[0]*100:.1f}%")
                
                # 最终输出
                output = self.model(sample)
                print(f"最终输出: {output.shape}")
                
        except Exception as e:
            print(f"特征维度验证失败: {e}")
        finally:
            self.model.train()
    
    def _print_final_model_info(self):
        """打印最终模型信息"""
        print("\n模型配置总结:")
        print(f"  高清旁路: {'启用' if EnhancementConfig.USE_HR_BYPASS else '禁用'}")
        print(f"  感知损失: {'启用' if EnhancementConfig.USE_PERCEPTUAL_LOSS else '禁用'}")
        print(f"  梯度损失: {'启用' if EnhancementConfig.USE_GRADIENT_LOSS else '禁用'}")
        
        # 计算开销总结
        if hasattr(self.model, 'use_hr_bypass') and self.model.use_hr_bypass:
            print(f"  计算开销: 增加约20-30% (轻量化设计)")
    
    def plot_training_curves(self):
        """绘制训练曲线 - 修复版：动态显示损失曲线"""
        
        # 根据配置决定子图数量
        use_perceptual = hasattr(self, 'train_perceptual_losses') and EnhancementConfig.USE_PERCEPTUAL_LOSS
        use_gradient = hasattr(self, 'train_gradient_losses') and EnhancementConfig.USE_GRADIENT_LOSS
        
        # 计算需要的子图行数
        n_loss_curves = 1  # 总损失曲线
        if use_perceptual:
            n_loss_curves += 1
        if use_gradient:
            n_loss_curves += 1
        
        # 创建子图网格
        n_rows = 2  # 固定2行
        n_cols = 3  # 固定3列
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 12))
        
        # 扁平化axes以便索引
        axes_flat = axes.flatten()
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # ========== 第1行：损失曲线 ==========
        current_ax = 0
        
        # 1. 总损失曲线
        axes_flat[current_ax].plot(epochs, self.train_losses, label='Train Total Loss', color='blue', linewidth=2)
        axes_flat[current_ax].plot(epochs, self.val_losses, label='Val Total Loss', color='red', linewidth=2)
        axes_flat[current_ax].set_xlabel('Epoch')
        axes_flat[current_ax].set_ylabel('Loss')
        axes_flat[current_ax].set_title('Total Loss Curve')
        axes_flat[current_ax].legend()
        axes_flat[current_ax].grid(True, alpha=0.3)
        current_ax += 1
        
        # 2. 像素损失曲线
        axes_flat[current_ax].plot(epochs, self.train_pixel_losses, label='Train Pixel Loss', color='green', linewidth=2)
        axes_flat[current_ax].plot(epochs, self.val_pixel_losses, label='Val Pixel Loss', color='orange', linewidth=2)
        axes_flat[current_ax].set_xlabel('Epoch')
        axes_flat[current_ax].set_ylabel('Pixel Loss')
        axes_flat[current_ax].set_title('Pixel Loss Curve')
        axes_flat[current_ax].legend()
        axes_flat[current_ax].grid(True, alpha=0.3)
        current_ax += 1
        
        # 3. 动态损失曲线：感知损失或梯度损失
        if use_perceptual and use_gradient:
            # 情况1：两个损失都启用 - 使用子图显示
            # 创建双Y轴图
            ax1 = axes_flat[current_ax]
            
            # 感知损失曲线（左轴）
            color1 = 'purple'
            ax1.plot(epochs, self.train_perceptual_losses, label='Train Perceptual Loss', 
                    color=color1, linewidth=2, alpha=0.7)
            ax1.plot(epochs, self.val_perceptual_losses, label='Val Perceptual Loss', 
                    color='brown', linewidth=2, alpha=0.7)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Perceptual Loss', color=color1)
            ax1.tick_params(axis='y', labelcolor=color1)
            ax1.set_title('Perceptual & Gradient Loss Curves')
            
            # 梯度损失曲线（右轴）
            ax2 = ax1.twinx()
            color2 = 'teal'
            ax2.plot(epochs, self.train_gradient_losses, label='Train Gradient Loss', 
                    color=color2, linewidth=2, linestyle='--', alpha=0.7)
            ax2.plot(epochs, self.val_gradient_losses, label='Val Gradient Loss', 
                    color='darkorange', linewidth=2, linestyle='--', alpha=0.7)
            ax2.set_ylabel('Gradient Loss', color=color2)
            ax2.tick_params(axis='y', labelcolor=color2)
            
            # 合并图例
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
            
            ax1.grid(True, alpha=0.3)
            
        elif use_perceptual:
            # 情况2：只有感知损失
            axes_flat[current_ax].plot(epochs, self.train_perceptual_losses, 
                                    label='Train Perceptual Loss', color='purple', linewidth=2)
            axes_flat[current_ax].plot(epochs, self.val_perceptual_losses, 
                                    label='Val Perceptual Loss', color='brown', linewidth=2)
            axes_flat[current_ax].set_xlabel('Epoch')
            axes_flat[current_ax].set_ylabel('Perceptual Loss')
            axes_flat[current_ax].set_title('Perceptual Loss Curve')
            axes_flat[current_ax].legend()
            axes_flat[current_ax].grid(True, alpha=0.3)
            
        elif use_gradient:
            # 情况3：只有梯度损失
            axes_flat[current_ax].plot(epochs, self.train_gradient_losses, 
                                    label='Train Gradient Loss', color='teal', linewidth=2)
            axes_flat[current_ax].plot(epochs, self.val_gradient_losses, 
                                    label='Val Gradient Loss', color='darkorange', linewidth=2)
            axes_flat[current_ax].set_xlabel('Epoch')
            axes_flat[current_ax].set_ylabel('Gradient Loss')
            axes_flat[current_ax].set_title('Gradient Loss Curve')
            axes_flat[current_ax].legend()
            axes_flat[current_ax].grid(True, alpha=0.3)
            
        else:
            # 情况4：都没有启用 - 留空或显示提示
            axes_flat[current_ax].text(0.5, 0.5, 'No perceptual or gradient loss\nconfigured in training',
                                    horizontalalignment='center', verticalalignment='center',
                                    transform=axes_flat[current_ax].transAxes, fontsize=12)
            axes_flat[current_ax].set_title('Additional Loss Curves')
            axes_flat[current_ax].axis('off')
        
        current_ax += 1
        
        # ========== 第2行：其他分析图 ==========
        
        # 4. 学习率曲线
        axes_flat[current_ax].plot(epochs, self.learning_rates, 
                                label='Learning Rate', color='darkblue', linewidth=2)
        axes_flat[current_ax].set_xlabel('Epoch')
        axes_flat[current_ax].set_ylabel('Learning Rate')
        axes_flat[current_ax].set_title('Learning Rate Schedule')
        axes_flat[current_ax].legend()
        axes_flat[current_ax].grid(True, alpha=0.3)
        axes_flat[current_ax].set_yscale('log')
        current_ax += 1
        
        # 5. 损失对比散点图
        axes_flat[current_ax].scatter(self.train_losses, self.val_losses, 
                                    alpha=0.6, color='blue', s=30)
        axes_flat[current_ax].set_xlabel('Train Loss')
        axes_flat[current_ax].set_ylabel('Validation Loss')
        axes_flat[current_ax].set_title('Train vs Validation Loss')
        
        # 添加对角线
        min_val = min(min(self.train_losses), min(self.val_losses))
        max_val = max(max(self.train_losses), max(self.val_losses))
        axes_flat[current_ax].plot([min_val, max_val], [min_val, max_val], 
                                'r--', alpha=0.5, label='y=x')
        axes_flat[current_ax].legend()
        axes_flat[current_ax].grid(True, alpha=0.3)
        current_ax += 1
        
        # 6. 损失占比饼图 - 修复版：包含梯度损失
        if len(self.train_losses) > 0 and len(self.train_pixel_losses) > 0:
            # 使用最后一轮的损失值
            last_pixel = self.train_pixel_losses[-1]
            
            last_perceptual = 0
            if use_perceptual and len(self.train_perceptual_losses) > 0:
                last_perceptual = self.train_perceptual_losses[-1]
            
            last_gradient = 0
            if use_gradient and len(self.train_gradient_losses) > 0:
                last_gradient = self.train_gradient_losses[-1]
            
            # 应用权重计算加权损失
            weighted_perceptual = last_perceptual * EnhancementConfig.PERCEPTUAL_LOSS_WEIGHT
            weighted_gradient = last_gradient * EnhancementConfig.GRADIENT_LOSS_WEIGHT
            
            # 计算总加权损失
            total_weighted = last_pixel + weighted_perceptual + weighted_gradient
            
            if total_weighted > 0:
                # 准备饼图数据
                labels = ['Pixel Loss']
                sizes = [last_pixel]
                colors = ['#ff9999']
                
                # 添加感知损失（如果启用）
                if use_perceptual and weighted_perceptual > 0:
                    labels.append('Perceptual Loss')
                    sizes.append(weighted_perceptual)
                    colors.append('#66b3ff')
                
                # 添加梯度损失（如果启用）
                if use_gradient and weighted_gradient > 0:
                    labels.append('Gradient Loss')
                    sizes.append(weighted_gradient)
                    colors.append('#99ff99')
                
                # 绘制饼图
                wedges, texts, autotexts = axes_flat[current_ax].pie(
                    sizes, labels=labels, colors=colors, autopct='%1.1f%%', 
                    startangle=90, textprops={'fontsize': 10}
                )
                
                # 美化百分比文本
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')
                
                axes_flat[current_ax].set_title('Loss Components (Last Epoch, Weighted)')
                
                # 添加图例显示实际数值
                legend_texts = []
                for i, label in enumerate(labels):
                    actual_value = sizes[i]
                    if label == 'Perceptual Loss':
                        actual_value = last_perceptual  # 显示未加权的原始值
                    elif label == 'Gradient Loss':
                        actual_value = last_gradient  # 显示未加权的原始值
                    
                    legend_texts.append(f"{label}: {actual_value:.4f}")
                
                # 在图例中显示数值
                axes_flat[current_ax].legend(wedges, legend_texts, 
                                            title="Loss Values", 
                                            loc="center left", 
                                            bbox_to_anchor=(1, 0, 0.5, 1))
            else:
                axes_flat[current_ax].text(0.5, 0.5, 'No loss data available\nfor pie chart',
                                        horizontalalignment='center', verticalalignment='center',
                                        transform=axes_flat[current_ax].transAxes, fontsize=12)
                axes_flat[current_ax].set_title('Loss Components')
                axes_flat[current_ax].axis('off')
        else:
            axes_flat[current_ax].text(0.5, 0.5, 'Insufficient data\nfor loss analysis',
                                    horizontalalignment='center', verticalalignment='center',
                                    transform=axes_flat[current_ax].transAxes, fontsize=12)
            axes_flat[current_ax].set_title('Loss Components')
            axes_flat[current_ax].axis('off')
        
        current_ax += 1
        
        # 隐藏多余的子图
        for i in range(current_ax, len(axes_flat)):
            axes_flat[i].axis('off')
        
        # 设置总标题
        title_parts = ['Enhancement Head Training Analysis']
        
        # 添加配置信息到标题
        config_info = []
        if EnhancementConfig.USE_PERCEPTUAL_LOSS:
            config_info.append(f"Perceptual(α={EnhancementConfig.PERCEPTUAL_LOSS_WEIGHT})")
        if EnhancementConfig.USE_GRADIENT_LOSS:
            config_info.append(f"Gradient(β={EnhancementConfig.GRADIENT_LOSS_WEIGHT})")
        if EnhancementConfig.USE_HR_BYPASS:
            config_info.append("HR-Bypass")
        
        if config_info:
            title_parts.append(f" [{', '.join(config_info)}]")
        
        plt.suptitle(''.join(title_parts), fontsize=16, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # 保存图像
        save_path = os.path.join(self.config.ENHANCEMENT_SAVE_DIR, "training_analysis.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"训练分析图已保存至: {save_path}")
        print(f"  配置: {'感知损失' if EnhancementConfig.USE_PERCEPTUAL_LOSS else '无感知损失'}, "
            f"{'梯度损失' if EnhancementConfig.USE_GRADIENT_LOSS else '无梯度损失'}")


def main():
    """Main function"""
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create trainer and start training
    trainer = EnhancementTrainer()
    best_val_loss = trainer.train()
    
    print(f"\nEnhancement head pre-training completed, best validation loss: {best_val_loss:.6f}")
    print(f"Pre-trained weights saved, ready for initializing the enhancement head of multi-task model")


if __name__ == "__main__":
    main()