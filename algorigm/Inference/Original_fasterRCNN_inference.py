import torch
import numpy as np
from PIL import Image
import torchvision
import os
import argparse
from glob import glob

from configs.detection_config import Config
from algorigm.models.FasterRCNN.Original_FasterRCNN import load_pretrained_model
from algorigm.utils.FasterRCNN_utils import visualize_detection


class TrashCanDetector:
    """TrashCan检测器"""
    
    def __init__(self, model_path, confidence_threshold=0.5):
        self.config = Config
        self.confidence_threshold = confidence_threshold
        
        # 加载模型
        self.model = load_pretrained_model(model_path)
        print(f"模型加载完成，使用设备: {self.config.DEVICE}")
    
    def preprocess_image(self, image_path):
        """预处理图片"""
        # 读取图片
        image = Image.open(image_path).convert("RGB")
        
        # 转换为Tensor
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
        ])
        image_tensor = transform(image)
        
        return image, image_tensor
    
    def detect(self, image_path):
        """检测图片中的物体"""
        # 预处理
        image, image_tensor = self.preprocess_image(image_path)
        
        # 移动到设备
        image_tensor = image_tensor.unsqueeze(0).to(self.config.DEVICE)
        
        # 推理
        with torch.no_grad():
            outputs = self.model(image_tensor)
        
        # 获取预测结果
        output = outputs[0]
        
        # 过滤低置信度预测
        keep_indices = output['scores'] > self.confidence_threshold
        boxes = output['boxes'][keep_indices].cpu().numpy()
        scores = output['scores'][keep_indices].cpu().numpy()
        labels = output['labels'][keep_indices].cpu().numpy()
        
        # 打印检测结果
        print(f"\n检测到 {len(boxes)} 个对象:")
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            class_name = self.config.CLASS_NAMES[label]
            print(f"  对象 {i+1}: {class_name} (置信度: {score:.3f}), 位置: {box.astype(int)}")
        
        return image, boxes, scores, labels
    
    def detect_batch(self, image_paths):
        """批量检测"""
        results = []
        
        for image_path in image_paths:
            print(f"\n处理: {image_path}")
            try:
                image, boxes, scores, labels = self.detect(image_path)
                results.append({
                    'image_path': image_path,
                    'image': image,
                    'boxes': boxes,
                    'scores': scores,
                    'labels': labels
                })
            except Exception as e:
                print(f"处理 {image_path} 时出错: {e}")
        
        return results
    
    def visualize(self, image_path, save_path=None):
        """可视化检测结果"""
        image, boxes, scores, labels = self.detect(image_path)
        
        # 创建可视化
        visualize_detection(
            image=image,
            boxes=boxes,
            scores=scores,
            labels=labels,
            class_names=self.config.CLASS_NAMES,
            class_colors=self.config.CLASS_COLORS,
            save_path=save_path
        )
    
    def save_results(self, image_path, output_dir=None):
        """保存检测结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取文件名
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        
        # 检测
        image, boxes, scores, labels = self.detect(image_path)
        
        # 保存可视化图片
        viz_path = os.path.join(output_dir, f"{name}_detected{ext}")
        self.visualize(image_path, viz_path)
        
        # 保存检测结果到文本文件
        txt_path = os.path.join(output_dir, f"{name}_results.txt")
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"图片: {filename}\n")
            f.write(f"检测到 {len(boxes)} 个对象:\n\n")
            
            for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
                class_name = self.config.CLASS_NAMES[label]
                x1, y1, x2, y2 = box
                f.write(f"对象 {i+1}:\n")
                f.write(f"  类别: {class_name}\n")
                f.write(f"  置信度: {score:.4f}\n")
                f.write(f"  位置: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]\n")
                f.write(f"  宽度: {x2-x1:.1f}, 高度: {y2-y1:.1f}\n")
                f.write("-" * 40 + "\n")
        
        print(f"结果已保存到: {output_dir}/")
        print(f"  可视化图片: {viz_path}")
        print(f"  检测结果: {txt_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='TrashCan水下垃圾检测')
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--folder', type=str, help='图片文件夹路径')
    parser.add_argument('--model', type=str, default=Config.BEST_MODEL_PATH,
                       help='模型路径')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--save', action='store_true',
                       help='是否保存结果')
    parser.add_argument('--output_dir', type=str, default="results/fasterrcnn",
                       help='结果保存目录')
    
    args = parser.parse_args()
    
    # 检查模型是否存在
    if not os.path.exists(args.model):
        print(f"模型文件 {args.model} 不存在")
        print("请先训练模型或指定正确的模型路径")
        return
    
    # 创建检测器
    detector = TrashCanDetector(args.model, args.threshold)
    
    # 处理单张图片
    if args.image:
        if os.path.exists(args.image):
            if args.save:
                detector.save_results(args.image)
            else:
                detector.visualize(args.image)
        else:
            print(f"图片不存在: {args.image}")
    
    # 处理文件夹
    elif args.folder:
        if os.path.exists(args.folder):
            # 获取所有图片文件
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            image_paths = []
            for ext in image_extensions:
                image_paths.extend(glob(os.path.join(args.folder, ext)))
            
            if len(image_paths) == 0:
                print(f"在 {args.folder} 中未找到图片文件")
                return
            
            print(f"找到 {len(image_paths)} 张图片")
            
            # 批量处理
            results = detector.detect_batch(image_paths[:10])  # 限制前10张
            
            # 保存结果
            if args.save:
                for result in results:
                    detector.save_results(result['image_path'])
        else:
            print(f"文件夹不存在: {args.folder}")
    
    else:
        print("请指定 --image 或 --folder 参数")
        print("\n使用示例:")
        print("  单张图片检测: python inference.py --image test.jpg")
        print("  批量图片检测: python inference.py --folder test_images/")
        print("  保存检测结果: python inference.py --image test.jpg --save")
        print("  自定义模型: python inference.py --image test.jpg --model checkpoints/my_model.pth")


if __name__ == "__main__":
    import torchvision
    main()