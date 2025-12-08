import torch
import numpy as np
import cv2
import os
import argparse
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time

from config import Config
from multi_task_model import create_multi_task_model
from enhancement_utils import ImageEnhancer


class MultiTaskInferencer:
    """多任务模型推理器"""
    
    def __init__(self, model_path, mode='both'):
        """
        初始化推理器
        
        Args:
            model_path: 模型路径
            mode: 推理模式 'detection_only', 'enhancement_only', 'both'
        """
        self.config = Config
        self.config.setup_output_dirs()
        self.mode = mode
        
        # 加载模型
        self.model = self.load_model(model_path)
        
        # 设置推理模式
        if mode == 'both':
            self.model.set_return_enhanced(True)
        else:
            self.model.set_return_enhanced(False)
        
        print(f"多任务推理器初始化完成，模式: {mode}")
    
    def load_model(self, model_path):
        """加载模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 创建多任务模型
        model = create_multi_task_model(
            use_simple_enhancement=Config.USE_SIMPLE_ENHANCEMENT_HEAD
        )
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=Config.DEVICE)
        
        # 加载状态字典
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(Config.DEVICE)
        model.eval()
        
        print(f"模型已从 {model_path} 加载")
        print(f"模型设备: {Config.DEVICE}")
        
        return model
    
    def preprocess_image(self, image_path):
        """预处理图像"""
        # 读取图像
        if isinstance(image_path, str):
            image = Image.open(image_path).convert("RGB")
        else:
            # 如果已经是PIL图像
            image = image_path
        
        # 转换为Tensor并归一化
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
        ])
        image_tensor = transform(image)
        
        return image, image_tensor
    
    def inference_single(self, image_path, confidence_threshold=0.5):
        """单张图像推理"""
        # 预处理
        image, image_tensor = self.preprocess_image(image_path)
        image_tensor = image_tensor.unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            if self.mode == 'both':
                # 同时进行检测和增强
                detections, enhanced_image = self.model([image_tensor])
                detection = detections[0]
                enhanced_image = enhanced_image[0]
                
                # 过滤低置信度检测
                keep_indices = detection['scores'] > confidence_threshold
                boxes = detection['boxes'][keep_indices].cpu().numpy()
                scores = detection['scores'][keep_indices].cpu().numpy()
                labels = detection['labels'][keep_indices].cpu().numpy()
                
                return {
                    'image': image,
                    'enhanced_image': enhanced_image,
                    'detections': {
                        'boxes': boxes,
                        'scores': scores,
                        'labels': labels
                    }
                }
                
            elif self.mode == 'detection_only':
                # 只进行检测
                detections = self.model([image_tensor])
                detection = detections[0]
                
                # 过滤低置信度检测
                keep_indices = detection['scores'] > confidence_threshold
                boxes = detection['boxes'][keep_indices].cpu().numpy()
                scores = detection['scores'][keep_indices].cpu().numpy()
                labels = detection['labels'][keep_indices].cpu().numpy()
                
                return {
                    'image': image,
                    'detections': {
                        'boxes': boxes,
                        'scores': scores,
                        'labels': labels
                    }
                }
                
            else:  # 'enhancement_only'
                # 只进行增强
                _, enhanced_image = self.model([image_tensor])
                enhanced_image = enhanced_image[0]
                
                return {
                    'image': image,
                    'enhanced_image': enhanced_image
                }
    
    def inference_batch(self, image_paths, confidence_threshold=0.5):
        """批量推理"""
        results = []
        
        for image_path in image_paths:
            print(f"处理: {os.path.basename(image_path)}")
            try:
                result = self.inference_single(image_path, confidence_threshold)
                results.append({
                    'image_path': image_path,
                    'result': result
                })
            except Exception as e:
                print(f"处理 {image_path} 时出错: {e}")
        
        return results
    
    def visualize_result(self, result, save_path=None, show=True):
        """可视化推理结果"""
        image = result['image']
        
        if self.mode == 'both':
            # 创建2x2子图
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 原始图像
            original_img = np.array(image)
            axes[0, 0].imshow(original_img)
            axes[0, 0].set_title("原始图像", fontsize=14, fontweight='bold')
            axes[0, 0].axis('off')
            
            # 增强图像
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            axes[0, 1].imshow(enhanced_img)
            axes[0, 1].set_title("增强图像", fontsize=14, fontweight='bold')
            axes[0, 1].axis('off')
            
            # 原始图像+检测结果
            axes[1, 0].imshow(original_img)
            detections = result['detections']
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='red', facecolor='none')
                    axes[1, 0].add_patch(rect)
                    if label < len(Config.CLASS_NAMES):
                        text = f"{Config.CLASS_NAMES[label]}: {score:.2f}"
                        axes[1, 0].text(x1, y1, text, 
                                       bbox=dict(facecolor='red', alpha=0.5), fontsize=8)
            axes[1, 0].set_title("原始图像+检测", fontsize=14, fontweight='bold')
            axes[1, 0].axis('off')
            
            # 增强图像+检测结果
            axes[1, 1].imshow(enhanced_img)
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='blue', facecolor='none')
                    axes[1, 1].add_patch(rect)
                    if label < len(Config.CLASS_NAMES):
                        text = f"{Config.CLASS_NAMES[label]}: {score:.2f}"
                        axes[1, 1].text(x1, y1, text, 
                                       bbox=dict(facecolor='blue', alpha=0.5), fontsize=8)
            axes[1, 1].set_title("增强图像+检测", fontsize=14, fontweight='bold')
            axes[1, 1].axis('off')
            
            plt.suptitle("多任务模型推理结果", fontsize=16, fontweight='bold', y=0.98)
            
        elif self.mode == 'detection_only':
            # 创建1x2子图
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            
            # 原始图像
            original_img = np.array(image)
            axes[0].imshow(original_img)
            axes[0].set_title("原始图像", fontsize=14, fontweight='bold')
            axes[0].axis('off')
            
            # 检测结果
            axes[1].imshow(original_img)
            detections = result['detections']
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='red', facecolor='none')
                    axes[1].add_patch(rect)
                    if label < len(Config.CLASS_NAMES):
                        text = f"{Config.CLASS_NAMES[label]}: {score:.2f}"
                        axes[1].text(x1, y1, text, 
                                   bbox=dict(facecolor='red', alpha=0.5), fontsize=8)
            axes[1].set_title("检测结果", fontsize=14, fontweight='bold')
            axes[1].axis('off')
            
            plt.suptitle("检测模型推理结果", fontsize=16, fontweight='bold', y=0.98)
            
        else:  # 'enhancement_only'
            # 创建1x2子图
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            
            # 原始图像
            original_img = np.array(image)
            axes[0].imshow(original_img)
            axes[0].set_title("原始图像", fontsize=14, fontweight='bold')
            axes[0].axis('off')
            
            # 增强图像
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            axes[1].imshow(enhanced_img)
            axes[1].set_title("增强图像", fontsize=14, fontweight='bold')
            axes[1].axis('off')
            
            plt.suptitle("增强模型推理结果", fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"可视化结果已保存: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def save_results(self, result, base_name, output_dir=None):
        """保存推理结果"""
        if output_dir is None:
            output_dir = Config.OUTPUT_DIR
        
        # 创建输出子目录
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_dir = os.path.join(output_dir, f"inference_{timestamp}_{base_name}")
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存原始图像
        original_path = os.path.join(save_dir, "original.jpg")
        result['image'].save(original_path)
        
        # 保存结果到JSON文件
        json_path = os.path.join(save_dir, "results.json")
        
        if self.mode == 'both':
            # 保存增强图像
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            enhanced_img = (enhanced_img * 255).astype(np.uint8)
            enhanced_path = os.path.join(save_dir, "enhanced.jpg")
            cv2.imwrite(enhanced_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
            
            # 保存检测结果
            detections = result['detections']
            detection_data = []
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                detection_data.append({
                    'bbox': box.tolist() if isinstance(box, np.ndarray) else box,
                    'score': float(score),
                    'label': int(label),
                    'class_name': Config.CLASS_NAMES[label] if label < len(Config.CLASS_NAMES) else 'unknown'
                })
            
            # 保存JSON
            with open(json_path, 'w') as f:
                json.dump({
                    'timestamp': timestamp,
                    'mode': 'both',
                    'detections': detection_data,
                    'detection_count': len(detection_data),
                    'image_paths': {
                        'original': original_path,
                        'enhanced': enhanced_path
                    }
                }, f, indent=2)
            
            # 可视化并保存
            viz_path = os.path.join(save_dir, "visualization.png")
            self.visualize_result(result, save_path=viz_path, show=False)
            
            print(f"结果已保存到: {save_dir}")
            print(f"  原始图像: {original_path}")
            print(f"  增强图像: {enhanced_path}")
            print(f"  检测结果: {json_path}")
            print(f"  可视化图: {viz_path}")
            
        elif self.mode == 'detection_only':
            # 保存检测结果
            detections = result['detections']
            detection_data = []
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                detection_data.append({
                    'bbox': box.tolist() if isinstance(box, np.ndarray) else box,
                    'score': float(score),
                    'label': int(label),
                    'class_name': Config.CLASS_NAMES[label] if label < len(Config.CLASS_NAMES) else 'unknown'
                })
            
            # 保存JSON
            with open(json_path, 'w') as f:
                json.dump({
                    'timestamp': timestamp,
                    'mode': 'detection_only',
                    'detections': detection_data,
                    'detection_count': len(detection_data),
                    'image_path': original_path
                }, f, indent=2)
            
            # 可视化并保存
            viz_path = os.path.join(save_dir, "visualization.png")
            self.visualize_result(result, save_path=viz_path, show=False)
            
            print(f"结果已保存到: {save_dir}")
            print(f"  原始图像: {original_path}")
            print(f"  检测结果: {json_path}")
            print(f"  可视化图: {viz_path}")
            
        else:  # 'enhancement_only'
            # 保存增强图像
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            enhanced_img = (enhanced_img * 255).astype(np.uint8)
            enhanced_path = os.path.join(save_dir, "enhanced.jpg")
            cv2.imwrite(enhanced_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
            
            # 保存JSON
            with open(json_path, 'w') as f:
                json.dump({
                    'timestamp': timestamp,
                    'mode': 'enhancement_only',
                    'image_paths': {
                        'original': original_path,
                        'enhanced': enhanced_path
                    }
                }, f, indent=2)
            
            # 可视化并保存
            viz_path = os.path.join(save_dir, "visualization.png")
            self.visualize_result(result, save_path=viz_path, show=False)
            
            print(f"结果已保存到: {save_dir}")
            print(f"  原始图像: {original_path}")
            print(f"  增强图像: {enhanced_path}")
            print(f"  可视化图: {viz_path}")
        
        return save_dir


def main():
    """主函数"""
    import torchvision
    import time
    
    parser = argparse.ArgumentParser(description='多任务模型推理')
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--folder', type=str, help='图片文件夹路径')
    parser.add_argument('--model', type=str, default=Config.MULTI_TASK_BEST_MODEL_PATH,
                       help='多任务模型路径')
    parser.add_argument('--mode', type=str, default='both',
                       choices=['detection_only', 'enhancement_only', 'both'],
                       help='推理模式')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='检测置信度阈值')
    parser.add_argument('--save', action='store_true',
                       help='是否保存结果')
    parser.add_argument('--show', action='store_true',
                       help='是否显示结果')
    
    args = parser.parse_args()
    
    # 检查模型是否存在
    if not os.path.exists(args.model):
        print(f"模型文件 {args.model} 不存在")
        print("请先训练多任务模型: python multi_task_trainer.py")
        return
    
    # 创建推理器
    inferencer = MultiTaskInferencer(args.model, mode=args.mode)
    
    # 处理单张图片
    if args.image:
        if os.path.exists(args.image):
            print(f"\n处理单张图片: {args.image}")
            result = inferencer.inference_single(args.image, args.threshold)
            
            if args.save:
                base_name = os.path.splitext(os.path.basename(args.image))[0]
                inferencer.save_results(result, base_name)
            
            if args.show:
                inferencer.visualize_result(result, show=True)
        else:
            print(f"图片不存在: {args.image}")
    
    # 处理文件夹
    elif args.folder:
        if os.path.exists(args.folder):
            # 获取所有图片文件
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_paths = []
            for ext in image_extensions:
                image_paths.extend(list(Path(args.folder).glob(f'*{ext}')))
                image_paths.extend(list(Path(args.folder).glob(f'*{ext.upper()}')))
            
            if len(image_paths) == 0:
                print(f"在 {args.folder} 中未找到图片文件")
                return
            
            print(f"找到 {len(image_paths)} 张图片")
            
            # 批量处理（限制前20张）
            image_paths = image_paths[:20]
            results = inferencer.inference_batch(image_paths, args.threshold)
            
            # 保存结果
            if args.save:
                for res in results:
                    base_name = os.path.splitext(os.path.basename(res['image_path']))[0]
                    inferencer.save_results(res['result'], base_name)
            
            # 显示第一张图片的结果
            if args.show and len(results) > 0:
                inferencer.visualize_result(results[0]['result'], show=True)
        else:
            print(f"文件夹不存在: {args.folder}")
    
    else:
        print("请指定 --image 或 --folder 参数")
        print("\n使用示例:")
        print("  单张图片推理: python multi_task_inference.py --image test.jpg")
        print("  批量图片推理: python multi_task_inference.py --folder test_images/")
        print("  只进行检测: python multi_task_inference.py --image test.jpg --mode detection_only")
        print("  只进行增强: python multi_task_inference.py --image test.jpg --mode enhancement_only")
        print("  保存结果: python multi_task_inference.py --image test.jpg --save")
        print("  显示结果: python multi_task_inference.py --image test.jpg --show")


if __name__ == "__main__":
    import torchvision
    main()