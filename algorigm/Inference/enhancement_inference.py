import torch
import numpy as np
import os
import cv2
import glob
from pathlib import Path
import argparse
from configs.enhancement_config import EnhancementConfig
from algorigm.models.Pretrain_enhancement_model.independent_enhancement_model import create_enhancement_model


class EnhancementInference:
    """增强模型推理器 - 批量处理图片"""
    
    def __init__(self, model_weights_path):
        """
        初始化推理器
        
        Args:
            model_weights_path: 模型权重路径（完整模型）
        """
        self.config = EnhancementConfig
        self.config.setup_dirs()
        
        # 加载完整模型
        self.model = self._load_complete_model(model_weights_path)
        
        print(f"Inference model loaded successfully")
        print(f"Device: {self.config.DEVICE}")
    
    def _load_complete_model(self, weights_path):
        """加载完整模型（必须包含backbone）"""
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found: {weights_path}")
        
        # 创建模型
        model = create_enhancement_model()
        checkpoint = torch.load(weights_path, map_location=self.config.DEVICE)
        
        print(f"\n=== Loading Model ===")
        print(f"Weights file: {weights_path}")
        print(f"Checkpoint keys: {list(checkpoint.keys())}")
        
        # 优先加载完整模型
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print("✅ Loaded complete model (backbone + enhancement head)")
        elif 'enhancement_head_state_dict' in checkpoint:
            # 如果只有增强头权重，尝试加载
            print("⚠️ Warning: Only enhancement head weights found!")
            if hasattr(model, 'enhancement_head'):
                model.enhancement_head.load_state_dict(
                    checkpoint['enhancement_head_state_dict']
                )
                print("✅ Loaded enhancement head (backbone uses pretrained weights)")
            else:
                raise ValueError("Model doesn't have enhancement_head attribute")
        else:
            # 尝试直接加载
            try:
                model.load_state_dict(checkpoint)
                print("✅ Directly loaded model weights")
            except Exception as e:
                raise ValueError(f"Failed to load weights: {e}")
        
        model.to(self.config.DEVICE)
        model.eval()
        
        # 打印模型信息
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")
        
        return model
    
    def preprocess_image(self, image_path, target_size=None):
        """
        预处理单张图像
        
        Args:
            image_path: 图像路径
            target_size: 目标尺寸 (height, width)，None则使用训练尺寸
            
        Returns:
            preprocessed_tensor: 预处理后的tensor [1, 3, H, W]
            original_size: 原始图像尺寸 (H, W)
            original_image: 原始图像（RGB格式）
        """
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # 保存原始尺寸
        original_size = img.shape[:2]  # (H, W)
        
        # BGR转RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 确定目标尺寸
        if target_size is None:
            target_h, target_w = self.config.IMAGE_SIZE
        else:
            target_h, target_w = target_size
        
        # Resize到目标尺寸
        img_resized = cv2.resize(img_rgb, (target_w, target_h), 
                                interpolation=cv2.INTER_CUBIC)
        
        # 转换为Tensor [0, 1]
        img_tensor = torch.from_numpy(img_resized).float() / 255.0
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        
        return img_tensor.to(self.config.DEVICE), original_size, img_rgb
    
    def enhance_image(self, image_path, output_size=None, return_tensor=False):
        """
        增强单张图像
        
        Args:
            image_path: 输入图像路径
            output_size: 输出图像尺寸 (H, W)，None则保持输入尺寸
            return_tensor: 是否返回tensor
        
        Returns:
            增强后的图像（numpy array）或tensor
        """
        # 预处理
        input_tensor, original_size, original_img = self.preprocess_image(
            image_path, 
            target_size=output_size
        )
        
        # 推理
        with torch.no_grad():
            enhanced_tensor = self.model(input_tensor)
        
        # 如果需要返回tensor
        if return_tensor:
            return enhanced_tensor
        
        # 转换为numpy图像
        enhanced_np = enhanced_tensor.squeeze(0).cpu().numpy()  # [3, H, W]
        enhanced_np = np.clip(enhanced_np, 0, 1)
        enhanced_np = np.transpose(enhanced_np, (1, 2, 0))  # [H, W, 3]
        
        # 如果需要调整回原始尺寸
        if output_size is None:
            target_h, target_w = self.config.IMAGE_SIZE
        else:
            target_h, target_w = output_size
        
        # 如果输出尺寸与预处理尺寸不同，调整大小
        if enhanced_np.shape[:2] != (target_h, target_w):
            enhanced_np = cv2.resize(enhanced_np, (target_w, target_h),
                                   interpolation=cv2.INTER_CUBIC)
        
        # 转换为uint8
        enhanced_uint8 = (enhanced_np * 255).astype(np.uint8)
        
        return enhanced_uint8
    
    def process_folder(self, input_folder, output_folder, 
                      image_extensions=None, resize_output=None):
        """
        批量处理文件夹中的所有图片
        
        Args:
            input_folder: 输入图片文件夹路径
            output_folder: 输出文件夹路径
            image_extensions: 图片扩展名列表，默认['.jpg', '.jpeg', '.png', '.bmp']
            resize_output: 输出图片尺寸 (H, W)，None则保持与输入相同
        """
        # 默认支持的图片格式
        if image_extensions is None:
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        # 创建输出文件夹
        os.makedirs(output_folder, exist_ok=True)
        
        # 获取所有图片文件
        image_files = []
        for ext in image_extensions:
            pattern = os.path.join(input_folder, f'*{ext}')
            image_files.extend(glob.glob(pattern))
            
            pattern = os.path.join(input_folder, f'*{ext.upper()}')
            image_files.extend(glob.glob(pattern))
        
        # 去重并排序
        image_files = sorted(list(set(image_files)))
        
        if not image_files:
            print(f"❌ No images found in {input_folder}")
            print(f"Supported extensions: {image_extensions}")
            return
        
        print(f"\nFound {len(image_files)} images in {input_folder}")
        print(f"Output folder: {output_folder}")
        
        # 处理每张图片
        processed_count = 0
        failed_count = 0
        
        for i, img_path in enumerate(image_files, 1):
            try:
                print(f"\rProcessing [{i}/{len(image_files)}]: {os.path.basename(img_path)}", 
                      end='', flush=True)
                
                # 增强图像
                enhanced_img = self.enhance_image(img_path, output_size=resize_output)
                
                # 生成输出路径
                filename = os.path.basename(img_path)
                name, ext = os.path.splitext(filename)
                output_filename = f"{name}_enhanced{ext}"
                output_path = os.path.join(output_folder, output_filename)
                
                # 保存图像
                cv2.imwrite(output_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
                
                processed_count += 1
                
            except Exception as e:
                print(f"\n❌ Failed to process {img_path}: {e}")
                failed_count += 1
                continue
        
        print(f"\n\n✅ Processing completed!")
        print(f"  Successfully processed: {processed_count} images")
        print(f"  Failed: {failed_count} images")
        print(f"  Output saved to: {output_folder}")
    
    def process_single(self, input_path, output_path=None, resize_output=None):
        """
        处理单张图片
        
        Args:
            input_path: 输入图片路径
            output_path: 输出图片路径，None则自动生成
            resize_output: 输出尺寸 (H, W)
        """
        if not os.path.exists(input_path):
            print(f"❌ Input image not found: {input_path}")
            return
        
        try:
            print(f"Processing: {input_path}")
            
            # 增强图像
            enhanced_img = self.enhance_image(input_path, output_size=resize_output)
            
            # 确定输出路径
            if output_path is None:
                # 自动生成输出路径
                input_dir = os.path.dirname(input_path)
                filename = os.path.basename(input_path)
                name, ext = os.path.splitext(filename)
                output_dir = os.path.join(input_dir, "enhanced_results")
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(output_dir, f"{name}_enhanced{ext}")
            else:
                # 确保输出目录存在
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # 保存图像（转回BGR格式）
            cv2.imwrite(output_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
            
            print(f"✅ Enhanced image saved to: {output_path}")
            
            return output_path
            
        except Exception as e:
            print(f"❌ Failed to process {input_path}: {e}")
            return None
    
    def test_model(self):
        """测试模型基本功能"""
        print("\n=== Testing Model ===")
        
        # 创建测试输入
        test_input = torch.randn(1, 3, 270, 480).to(self.config.DEVICE)
        
        with torch.no_grad():
            test_output = self.model(test_input)
        
        print(f"Input shape: {test_input.shape}")
        print(f"Output shape: {test_output.shape}")
        print(f"Output range: [{test_output.min():.3f}, {test_output.max():.3f}]")
        
        if test_output.min() >= 0 and test_output.max() <= 1:
            print("✅ Model output is in valid range [0, 1]")
        else:
            print("⚠️ Model output range is abnormal")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Enhancement Model Inference')
    
    # 必须参数：模型权重
    parser.add_argument('--weights', type=str, required=True,
                       help='Path to model weights (complete model)')
    
    # 输入输出模式
    parser.add_argument('--input', type=str, required=True,
                       help='Input image or folder path')
    parser.add_argument('--output', type=str, default=None,
                       help='Output image or folder path')
    
    # 处理选项
    parser.add_argument('--mode', type=str, default='auto',
                       choices=['single', 'folder', 'auto'],
                       help='Processing mode: single image or folder (auto detects)')
    parser.add_argument('--resize', type=str, default=None,
                       help='Output size in format "height,width" (e.g., "480,640")')
    parser.add_argument('--ext', type=str, default='jpg,jpeg,png,bmp',
                       help='Image extensions for folder processing (comma separated)')
    
    # 其他选项
    parser.add_argument('--test', action='store_true',
                       help='Test model only, no processing')
    
    args = parser.parse_args()
    
    # 检查权重文件
    if not os.path.exists(args.weights):
        print(f"❌ Model weights not found: {args.weights}")
        
        # 尝试在默认目录中查找
        from enhancement_config import EnhancementConfig
        checkpoint_dir = EnhancementConfig.ENHANCEMENT_SAVE_DIR
        
        if os.path.exists(checkpoint_dir):
            print(f"\nAvailable weights in {checkpoint_dir}:")
            for f in os.listdir(checkpoint_dir):
                if f.endswith('.pth'):
                    print(f"  - {os.path.join(checkpoint_dir, f)}")
        
        return
    
    # 创建推理器
    print(f"Loading model from: {args.weights}")
    inferencer = EnhancementInference(args.weights)
    
    # 测试模式
    if args.test:
        inferencer.test_model()
        return
    
    # 解析输出尺寸
    resize_output = None
    if args.resize:
        try:
            h, w = map(int, args.resize.split(','))
            resize_output = (h, w)
            print(f"Output size: {h}x{w}")
        except:
            print(f"⚠️ Invalid resize format: {args.resize}")
    
    # 解析图片扩展名
    extensions = [f".{ext.strip()}" for ext in args.ext.split(',')]
    
    # 确定处理模式
    if args.mode == 'auto':
        if os.path.isdir(args.input):
            args.mode = 'folder'
        elif os.path.isfile(args.input):
            args.mode = 'single'
        else:
            print(f"❌ Input path does not exist: {args.input}")
            return
    
    # 执行处理
    if args.mode == 'single':
        # 单张图片处理
        inferencer.process_single(
            input_path=args.input,
            output_path=args.output,
            resize_output=resize_output
        )
    
    elif args.mode == 'folder':
        # 文件夹批量处理
        if not os.path.isdir(args.input):
            print(f"❌ Input is not a folder: {args.input}")
            return
        
        # 确定输出文件夹
        if args.output is None:
            # 自动创建输出文件夹
            output_folder = os.path.join(args.input, "enhanced_results")
        else:
            output_folder = args.output
        
        inferencer.process_folder(
            input_folder=args.input,
            output_folder=output_folder,
            image_extensions=extensions,
            resize_output=resize_output
        )
    
    print("\n✅ Inference completed!")


if __name__ == "__main__":
    main()