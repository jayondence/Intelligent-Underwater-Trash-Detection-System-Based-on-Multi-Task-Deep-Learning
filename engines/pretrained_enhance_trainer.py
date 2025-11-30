import os
import torch
import torch.nn as nn
import torch.optim as optim
import time
import datetime
from tqdm import tqdm
import torch.nn.functional as F
import torchvision
import matplotlib.pyplot as plt

# 🆕 简单可视化函数 - 英文标签
def plot_simple_loss_curves(train_losses, val_losses, save_path):
    """简单绘制损失曲线 - 英文标签"""
    plt.figure(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Loss curve saved: {save_path}")

# 边缘损失
def edge_loss(pred, target):
    """计算边缘损失 (基于 Sobel 算子)"""
    device = pred.device
    # 定义 Sobel 核
    kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    
    # 扩展到 3 通道 (适配 RGB 图像)
    kernel_x = kernel_x.repeat(3, 1, 1, 1)
    kernel_y = kernel_y.repeat(3, 1, 1, 1)
    
    # 计算梯度 (padding=1 保持尺寸不变)
    pred_gx = F.conv2d(pred, kernel_x, padding=1, groups=3)
    pred_gy = F.conv2d(pred, kernel_y, padding=1, groups=3)
    target_gx = F.conv2d(target, kernel_x, padding=1, groups=3)
    target_gy = F.conv2d(target, kernel_y, padding=1, groups=3)
    
    # 计算梯度的 L1 损失
    return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)

class EnhancerTrainer:
    """增强头训练器 - 适配YAML配置版本"""
    
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = config['device']
        
        # 移动到设备
        self.model = self.model.to(self.device)
        
        # 设置优化器
        self.optimizer = self._setup_optimizer()
        
        # 设置损失函数
        self.criterion = self._setup_criterion()
        
        # 训练状态
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        # 创建保存目录
        os.makedirs(config['save_dir'], exist_ok=True)
        
        print("✅ Trainer initialized")

    def _setup_optimizer(self):
        """设置优化器 - 只训练增强头和适配器"""
        # 获取需要训练的参数
        trainable_params = []
        for name, param in self.model.named_parameters():
            if 'enhancer' in name or 'adapter' in name:
                param.requires_grad = True
                trainable_params.append(param)
            else:
                param.requires_grad = False
        
        print(f"📊 Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
        
        return optim.Adam(
            trainable_params, 
            lr=self.config['lr'],
            weight_decay=self.config.get('weight_decay', 1e-5)
        )
    
    def _setup_criterion(self):
        """设置损失函数 - 复合损失（修复版本）"""
        class CompositeLoss(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.l1_loss = nn.L1Loss()
                self.config = config
                
                # 感知损失（如果配置了）
                if config.get('use_perceptual_loss', False):
                    try:
                        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:16]
                    except:
                        vgg = torchvision.models.vgg16(pretrained=True).features[:16]
                    
                    for param in vgg.parameters():
                        param.requires_grad = False
                    self.vgg = vgg.to(config['device'])
                    self.vgg.eval()
                    print("✅ VGG16 perceptual loss loaded")
                else:
                    self.vgg = None
                    
            def forward(self, pred, target):
                # L1像素损失
                l1_loss = self.l1_loss(pred, target)
                
                # 感知损失
                perceptual_loss = 0
                if self.vgg is not None:
                    with torch.no_grad():
                        target_features = self.vgg(self._normalize(target))
                    pred_features = self.vgg(self._normalize(pred))
                    perceptual_loss = F.l1_loss(pred_features, target_features)
                
                # 边缘损失
                e_loss = edge_loss(pred, target)
                
                # 总损失计算
                p_weight = self.config.get('perceptual_weight', 0.1)
                total_loss = l1_loss + p_weight * perceptual_loss + 0.5 * e_loss
                
                return total_loss, {
                    'l1_loss': l1_loss, 
                    'perceptual_loss': perceptual_loss,
                    'edge_loss': e_loss
                }
            
            def _normalize(self, x):
                # VGG网络需要的标准化
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
                return (x - mean) / std
        
        return CompositeLoss(self.config)
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0
        num_batches = len(self.train_loader)
        
        progress_bar = tqdm(self.train_loader, desc=f'Train Epoch {self.current_epoch}')
        
        for batch_idx, (raw_imgs, ref_imgs) in enumerate(progress_bar):
            raw_imgs = raw_imgs.to(self.device)
            ref_imgs = ref_imgs.to(self.device)
            
            self.optimizer.zero_grad()
            enhanced_imgs = self.model(raw_imgs)
            
            total_loss, loss_dict = self.criterion(enhanced_imgs, ref_imgs)
            total_loss.backward()
            
            if self.config.get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['grad_clip']
                )
            
            self.optimizer.step()
            epoch_loss += total_loss.item()
            
            progress_bar.set_postfix({
                'Loss': f'{total_loss.item():.4f}',
                'L1': f'{loss_dict["l1_loss"].item():.4f}'
            })
        
        return epoch_loss / num_batches
    
    def validate(self):
        """验证"""
        self.model.eval()
        val_loss = 0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for raw_imgs, ref_imgs in tqdm(self.val_loader, desc='Validation'):
                raw_imgs = raw_imgs.to(self.device)
                ref_imgs = ref_imgs.to(self.device)
                
                enhanced_imgs = self.model(raw_imgs)
                total_loss, _ = self.criterion(enhanced_imgs, ref_imgs)
                val_loss += total_loss.item()
        
        return val_loss / num_batches
    
    def save_enhancer_weights(self, epoch, is_best=False,checkpoint_type="best"):
        """保存检查点 - 支持多种格式"""
        checkpoint_format = self.config.get('checkpoint_format', ["full", "enhancer_adapter","enhancer_only"])
        
        base_save_path = os.path.join(
            self.config['save_dir'], 
            f'enhancer_epoch_{epoch:03d}'
        )
        
        # 根据配置保存不同格式
        if checkpoint_type=="regular":
            if "full" in checkpoint_format:
                full_checkpoint = {
                    'epoch': epoch,
                    'enhancer_state_dict': self.model.enhancer.state_dict(),
                    'adapter_state_dict': self.model.adapter.state_dict(),
                    'encoder_state_dict': self.model.backbone.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': self.train_losses,
                    'val_loss': self.val_losses,
                    'config': self.config
                }
                checkpoint_path = base_save_path + '_full.pth'
                torch.save(full_checkpoint, checkpoint_path)
                print(f"💾 Full model saved: {checkpoint_path}")
                
            if "enhancer_adapter" in checkpoint_format:
                enhancer_adapter_checkpoint = {
                    'enhancer': self.model.enhancer.state_dict(),
                    'adapter': self.model.adapter.state_dict()
                }
                checkpoint_path = base_save_path + '_enhancer_adapter.pth'
                torch.save(enhancer_adapter_checkpoint, checkpoint_path)
                print(f"💾 Enhancer+adapter saved: {checkpoint_path}")
                
            if "enhancer_only" in checkpoint_format:
                enhancer_checkpoint = self.model.enhancer.state_dict()
                checkpoint_path = base_save_path + '_enhancer_only.pth'
                torch.save(enhancer_checkpoint, checkpoint_path)
                print(f"💾 Enhancer only saved: {checkpoint_path}")
        
        # 🆕 只有最佳模型时才保存最佳模型文件
        if checkpoint_type=="best" and is_best:
            best_path = os.path.join(self.config['save_dir'], 'enhancer_best.pth')
            best_checkpoint = {
                'epoch': epoch,
                'enhancer_state_dict': self.model.enhancer.state_dict(),
                'adapter_state_dict': self.model.adapter.state_dict(),
                'encoder_state_dict': self.model.backbone.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_loss': self.train_losses,
                'val_loss': self.val_losses,
                'config': self.config
            }
            torch.save(best_checkpoint, best_path)
            print(f"🏆 Best model saved: {best_path}")
    
    def train(self):
        """主训练循环"""
        print("🎯 Start enhancer pre-training...")
        start_time = time.time()
        
        for epoch in range(self.current_epoch, self.config['epochs']):
            self.current_epoch = epoch
            
            print(f"\n{'='*50}")
            print(f"Epoch [{epoch+1}/{self.config['epochs']}]")
            print(f"{'='*50}")
            
            # 训练
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # 验证
            val_loss = self.validate()
            self.val_losses.append(val_loss)
            
            # 打印结果
            print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            # 🆕 判断是否为最佳模型
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                print(f"🏆 New best validation loss: {val_loss:.6f}")
            
            # 🆕 保存检查点逻辑：定期保存或最佳模型
            if is_best:
                checkpoint_type = "best"
                self.save_enhancer_weights(epoch, is_best=is_best)
                print(f"💾 Checkpoint saved ({checkpoint_type})")

            if (epoch + 1) % self.config.get('save_interval', 10) == 0:
                checkpoint_type = "regular"
                self.save_enhancer_weights(epoch, is_best=is_best,checkpoint_type=checkpoint_type)
                print(f"💾 Checkpoint saved ({checkpoint_type})")

            # 学习率调度
            if hasattr(self, 'scheduler'):
                self.scheduler.step()
        
        # 🆕 只在训练结束时保存一次损失曲线
        final_save_path = os.path.join(self.config['save_dir'], 'final_loss_curve.png')
        plot_simple_loss_curves(self.train_losses, self.val_losses, final_save_path)
        
        # 训练完成
        total_time = time.time() - start_time
        print(f"\n🎉 Training completed! Total time: {datetime.timedelta(seconds=int(total_time))}")
        print(f"🏆 Best validation loss: {self.best_val_loss:.6f}")
        
        # 保存最终模型（不标记为最佳）
        self.save_enhancer_weights(self.config['epochs'] - 1, is_best=False)
        print("💾 Final model saved")