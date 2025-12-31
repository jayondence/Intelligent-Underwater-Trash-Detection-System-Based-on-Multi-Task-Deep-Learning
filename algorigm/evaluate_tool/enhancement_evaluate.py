import torch
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from configs.enhancement_config import EnhancementConfig
from algorigm.dataset_loader.UIEB_loader import get_enhancement_dataloaders
from algorigm.models.Pretrain_enhancement_model.independent_enhancement_model import create_enhancement_model


class SimpleEnhancementEvaluator:
    """简单增强模型评估器"""
    
    def __init__(self, model_weights_path, output_dir=None):
        self.config = EnhancementConfig
        self.config.setup_dirs()
        
        # 设置输出目录
        if output_dir is None:
            self.output_dir = os.path.join(self.config.ENHANCEMENT_SAVE_DIR, "evaluation_results")
        else:
            self.output_dir = output_dir
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载模型
        self.model = self._load_model(model_weights_path)
        
        print(f"Simple evaluator initialized")
        print(f"Output directory: {self.output_dir}")
        print(f"NORMALIZE: {EnhancementConfig.NORMALIZE}")
    
    def _load_model(self, weights_path):
        """加载模型 - 确保加载完整模型"""
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        
        # 创建模型
        model = create_enhancement_model()
        checkpoint = torch.load(weights_path, map_location=self.config.DEVICE)
        
        print(f"\n=== Loading Model ===")
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        # 关键：先尝试加载完整模型
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("✅ Loaded FULL model (backbone + enhancement head)")
            
        elif 'enhancement_head_state_dict' in checkpoint:
            print("❌ Warning: Only enhancement head weights found!")
            print("   Backbone will remain randomly initialized!")
            
            # 尝试加载增强头
            if hasattr(model, 'enhancement_head'):
                # 加载增强头
                model.enhancement_head.load_state_dict(
                    checkpoint['enhancement_head_state_dict']
                )
                print("✅ Loaded enhancement head weights")
                
                # 关键：检查backbone是否冻结
                if hasattr(model, 'backbone'):
                    # 如果配置要求冻结backbone，确保它确实是冻结的
                    if EnhancementConfig.FREEZE_BACKBONE:
                        for param in model.backbone.parameters():
                            param.requires_grad = False
                        print("✅ Backbone frozen (as per config)")
            else:
                print("❌ Model doesn't have enhancement_head attribute")
                return None
        else:
            try:
                model.load_state_dict(checkpoint)
                print("✅ Directly loaded model weights")
            except Exception as e:
                print(f"❌ Failed to load weights: {e}")
                return None
        
        # 打印模型信息
        print(f"\n=== Model Info ===")
        print(f"Model type: {type(model)}")
        
        # 检查backbone状态
        if hasattr(model, 'backbone'):
            backbone_params = sum(p.numel() for p in model.backbone.parameters())
            backbone_trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
            print(f"Backbone parameters: {backbone_params:,}")
            print(f"Backbone trainable: {backbone_trainable:,}")
        
        # 检查增强头状态
        if hasattr(model, 'enhancement_head'):
            head_params = sum(p.numel() for p in model.enhancement_head.parameters())
            print(f"Enhancement head parameters: {head_params:,}")
        
        model.to(self.config.DEVICE)
        model.eval()
        return model
    
    def evaluate_validation_set(self, num_samples=5):
        """评估验证集"""
        if self.model is None:
            print("❌ Model not loaded properly")
            return 0.0, []
        
        # 获取验证集
        _, val_loader = get_enhancement_dataloaders()
        
        losses = []
        pixel_losses = []
        
        print(f"\nEvaluating validation set ({num_samples} samples)...")
        
        sample_count = 0
        
        for batch_idx, (raw_batch, ref_batch) in enumerate(val_loader):
            batch_size = raw_batch.shape[0]
            
            # 如果已经评估了足够的样本，停止
            if sample_count >= num_samples:
                break
            
            # 移到GPU
            raw_batch = raw_batch.to(self.config.DEVICE)
            ref_batch = ref_batch.to(self.config.DEVICE)
            
            # 推理
            with torch.no_grad():
                enhanced_batch = self.model(raw_batch)
                loss, loss_dict = self.model.compute_loss(enhanced_batch, ref_batch)
            
            # 记录损失
            losses.append(loss.item())
            if 'pixel_loss' in loss_dict:
                pixel_losses.append(loss_dict['pixel_loss'].item())
            
            # 可视化第一个批次的第一个样本
            if batch_idx == 0:
                self._visualize_sample(
                    raw_batch[0], 
                    enhanced_batch[0], 
                    ref_batch[0], 
                    loss.item()
                )
            
            sample_count += batch_size
            print(f"  Batch {batch_idx+1}: loss = {loss.item():.6f}")
        
        # 计算统计信息
        if losses:
            avg_loss = np.mean(losses)
            avg_pixel_loss = np.mean(pixel_losses) if pixel_losses else 0
            
            print(f"\nEvaluation Results:")
            print(f"  Average Total Loss: {avg_loss:.6f}")
            print(f"  Average Pixel Loss: {avg_pixel_loss:.6f}")
            print(f"  Min Loss: {np.min(losses):.6f}")
            print(f"  Max Loss: {np.max(losses):.6f}")
            print(f"  Std Loss: {np.std(losses):.6f}")
            
            return avg_loss, losses
        else:
            print("❌ No samples evaluated")
            return 0.0, []
    
    def _tensor_to_image(self, tensor):
        """Tensor转图像用于显示"""
        with torch.no_grad():
            tensor = tensor.cpu()
            
            # 确保范围在[0,1]
            tensor = torch.clamp(tensor, 0, 1)
            
            # 如果是4维 [B, C, H, W]，取第一个
            if tensor.dim() == 4:
                tensor = tensor[0]
            
            # 转换为 [H, W, C] 格式
            if tensor.dim() == 3 and tensor.shape[0] == 3:
                tensor = tensor.permute(1, 2, 0)
            
            return tensor.numpy()
    
    def _visualize_sample(self, raw_tensor, enhanced_tensor, ref_tensor, loss_value):
        """可视化单个样本"""
        # 转换为图像
        raw_img = self._tensor_to_image(raw_tensor)
        enhanced_img = self._tensor_to_image(enhanced_tensor)
        ref_img = self._tensor_to_image(ref_tensor)
        
        # 打印范围信息
        print(f"\nImage Value Ranges:")
        print(f"  Raw: [{raw_img.min():.3f}, {raw_img.max():.3f}]")
        print(f"  Enhanced: [{enhanced_img.min():.3f}, {enhanced_img.max():.3f}]")
        print(f"  Reference: [{ref_img.min():.3f}, {ref_img.max():.3f}]")
        
        # 创建可视化
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # Raw Image
        axes[0].imshow(raw_img)
        axes[0].set_title("Raw Image", fontsize=12)
        axes[0].axis('off')
        
        # Enhanced Image
        axes[1].imshow(enhanced_img)
        axes[1].set_title(f"Enhanced\nLoss: {loss_value:.4f}", fontsize=12)
        axes[1].axis('off')
        
        # Reference Image
        axes[2].imshow(ref_img)
        axes[2].set_title("Reference", fontsize=12)
        axes[2].axis('off')
        
        # Difference between Enhanced and Reference
        diff_img = np.abs(enhanced_img - ref_img)
        diff_mean = np.mean(diff_img)
        
        axes[3].imshow(diff_img, cmap='hot')
        axes[3].set_title(f"Difference\nMean: {diff_mean:.4f}", fontsize=12)
        axes[3].axis('off')
        
        plt.suptitle("Enhancement Model Evaluation", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 保存图像 - 修改部分：检查并创建目录
        if self.output_dir is None:
            # 默认保存到配置的目录
            self.output_dir = os.path.join(self.config.ENHANCEMENT_SAVE_DIR, "evaluation_results")
        
        # 确保目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        save_path = os.path.join(self.output_dir, "evaluation_result.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
        print(f"\nVisualization saved to: {save_path}")
        
        # 单独保存增强结果
        enhanced_save_path = os.path.join(self.config.ENHANCEMENT_SAVE_DIR, "enhanced_output.png")
        enhanced_img_uint8 = (enhanced_img * 255).astype(np.uint8)
        plt.imsave(enhanced_save_path, enhanced_img_uint8)
        print(f"Enhanced image saved to: {enhanced_save_path}")
    
    def evaluate_single_image(self, image_path, output_path=None):
        """评估单张图像（无参考图像）"""
        if self.model is None:
            print("❌ Model not loaded properly")
            return None
        
        # 预处理图像（与训练时一致）
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Failed to load image: {image_path}")
            return None
        
        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize到训练尺寸
        target_h, target_w = EnhancementConfig.IMAGE_SIZE
        img_resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        
        # 转换为Tensor [0, 1]
        img_tensor = torch.from_numpy(img_resized).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]
        img_tensor = img_tensor.to(self.config.DEVICE)
        
        # 推理
        with torch.no_grad():
            enhanced_tensor = self.model(img_tensor)
        
        # 转换为图像
        enhanced_img = self._tensor_to_image(enhanced_tensor)
        
        # 可视化
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        axes[0].imshow(img_resized)
        axes[0].set_title("Input Image", fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(enhanced_img)
        axes[1].set_title("Enhanced Output", fontsize=12)
        axes[1].axis('off')
        
        plt.suptitle("Single Image Enhancement", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # 保存结果
        if output_path is None:
            output_path = os.path.join(
                self.config.ENHANCEMENT_SAVE_DIR, 
                f"enhanced_{os.path.basename(image_path)}"
            )
        
        # 保存对比图
        plt.savefig(output_path.replace('.png', '_comparison.png'), dpi=150, bbox_inches='tight')
        
        # 保存增强图像
        enhanced_img_uint8 = (enhanced_img * 255).astype(np.uint8)
        plt.imsave(output_path, enhanced_img_uint8)
        
        print(f"\nEnhanced image saved to: {output_path}")
        plt.show()
        
        return enhanced_img


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced Model Evaluation')
    parser.add_argument('--weights', type=str, 
                       default=EnhancementConfig.ENHANCEMENT_BEST_MODEL_PATH,
                       help='Path to model weights')
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of samples to evaluate')
    parser.add_argument('--single', type=str, default=None,
                       help='Path to single image for evaluation (no reference)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output path for single image evaluation')
    
    args = parser.parse_args()
    
    # 智能查找权重文件
    weights_path = args.weights
    
    # 如果不是完整路径，尝试在保存目录中查找
    if not os.path.exists(weights_path):
        save_dir = EnhancementConfig.ENHANCEMENT_SAVE_DIR
        if os.path.exists(save_dir):
            # 查找所有.pth文件
            pth_files = [f for f in os.listdir(save_dir) if f.endswith('.pth')]
            
            if not pth_files:
                print(f"❌ No weight files found in {save_dir}")
                return
            
            # 如果指定了文件名，尝试匹配
            if os.path.basename(args.weights) in pth_files:
                weights_path = os.path.join(save_dir, os.path.basename(args.weights))
            else:
                # 使用第一个找到的文件
                weights_path = os.path.join(save_dir, pth_files[0])
                print(f"⚠️ Using found weight file: {weights_path}")
    
    if not os.path.exists(weights_path):
        print(f"❌ Weight file not found: {args.weights}")
        print(f"Available weight files in {EnhancementConfig.ENHANCEMENT_SAVE_DIR}:")
        for f in os.listdir(EnhancementConfig.ENHANCEMENT_SAVE_DIR):
            if f.endswith('.pth'):
                print(f"  - {f}")
        return
    
    print(f"Using weights: {weights_path}")
    
    # 创建评估器
    evaluator = SimpleEnhancementEvaluator(weights_path)
    
    if evaluator.model is None:
        print("❌ Failed to load model")
        return
    
    if args.single:
        # 评估单张图像
        evaluator.evaluate_single_image(args.single, args.output)
    else:
        # 评估验证集
        avg_loss, losses = evaluator.evaluate_validation_set(num_samples=args.samples)
        
        if losses:
            print(f"\n✅ Evaluation completed!")
            print(f"Average loss: {avg_loss:.6f}")
            
            # 额外信息：如果loss太高，给出建议
            if avg_loss > 0.1:
                print(f"\n⚠️ High loss detected (> 0.1)")
                print("Suggestions:")
                print("  1. Check if model is properly trained")
                print("  2. Verify data preprocessing consistency")
                print("  3. Check color space conversion (BGR vs RGB)")
                print("  4. Ensure input image size matches training size")


if __name__ == "__main__":
    main()