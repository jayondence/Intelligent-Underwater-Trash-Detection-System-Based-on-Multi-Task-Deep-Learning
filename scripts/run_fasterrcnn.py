import torch
import torch.optim as optim
import numpy as np
import os
import argparse

import sys
import os

# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（上一级目录）
project_root = os.path.dirname(current_dir)
# 将项目根目录添加到Python路径
sys.path.insert(0, project_root)

from configs.detection_config import Config
from algorigm.train_engine.FasterRCNN_trainer import Trainer
from algorigm.evaluate_tool.Original_FasterRCNN_evaluate import Evaluator
from algorigm.Inference.Original_fasterRCNN_inference import TrashCanDetector
from glob import glob

class FasterRCNNRunner:
    def Train(self):
        """训练模型函数"""
        # 设置随机种子
        torch.manual_seed(42)
        np.random.seed(42)
        
        # 创建训练器并开始训练
        trainer = Trainer()
        best_mAP = trainer.train()

        print(f"\n训练完成，最佳模型已保存到: {Config.BEST_MODEL_PATH}")
        print(f"最终最佳mAP: {best_mAP:.4f}")
        
    def Evaluate(self, model_path=None, save_dir=None):
        """评估模型函数"""
        
        if not os.path.exists(model_path):
            print(f"Model file {model_path} does not exist, please train the model first")
            return
        
        # Create evaluator
        evaluator = Evaluator(model_path, save_dir)
        
        # Evaluate model
        coco_metrics, custom_mAP, ap_per_class = evaluator.evaluate(
            confidence_threshold=0.5
        )
        
        # Print results
        evaluator.print_results(coco_metrics, custom_mAP, ap_per_class)
        
        # Plot analysis charts
        print("\nGenerating analysis charts...")
        evaluator.plot_evaluation_metrics(coco_metrics, custom_mAP, ap_per_class)
        
        # Or use the comprehensive report function
        evaluator.plot_performance_summary(coco_metrics, custom_mAP, ap_per_class)
        
        # Visualize results
        evaluator.visualize_results(num_images=3, confidence_threshold=0.5)
        
    def Inference(self, model_path=None, image_path=None, folder_path=None, threshold=0.5, save=False,output_dir="results/fasterrcnn"):
        """推理函数"""
       
        # 检查模型是否存在
        if not os.path.exists(model_path):
            print(f"模型文件 {model_path} 不存在")
            print("请先训练模型或指定正确的模型路径")
            return
        
        # 创建检测器
        detector = TrashCanDetector(model_path, threshold)
        
        # 处理单张图片
        if image_path:
            if os.path.exists(image_path):
                if save:
                    detector.save_results(image_path)
                else:
                    detector.visualize(image_path)
            else:
                print(f"图片不存在: {image_path}")
        
        # 处理文件夹
        elif folder_path:
            if os.path.exists(folder_path):
                # 获取所有图片文件
                image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
                image_paths = []
                for ext in image_extensions:
                    image_paths.extend(glob(os.path.join(folder_path, ext)))
                
                if len(image_paths) == 0:
                    print(f"在 {folder_path} 中未找到图片文件")
                    return
                
                print(f"找到 {len(image_paths)} 张图片")
                
                # 批量处理
                results = detector.detect_batch(image_paths[:10])  # 限制前10张
                
                # 保存结果
                if save:
                    for result in results:
                        detector.save_results(result['image_path'], output_dir=output_dir)
            else:
                print(f"文件夹不存在: {folder_path}")
        
        else:
            print("请指定 --image 或 --folder 参数")
            print("\n使用示例:")
            print("  单张图片检测: python inference.py --image test.jpg")
            print("  批量图片检测: python inference.py --folder test_images/")
            print("  保存检测结果: python inference.py --image test.jpg --save")
            print("  自定义模型: python inference.py --image test.jpg --model checkpoints/my_model.pth")
            
def run_fasterrcnn(mode,model_path=None, save_path=None, image_path=None, folder_path=None, threshold=0.5, save=False, output_dir="results/fasterrcnn"):
    """运行FasterRCNN的主函数"""
    # 创建运行器
    runner=FasterRCNNRunner()
    
    # 根据模式执行相应操作
    if mode == 'train':
        runner.Train()
        
    elif mode == 'evaluate':
        runner.Evaluate(model_path=model_path, save_dir=save_path)
    
    elif mode == 'inference':
        runner.Inference(model_path=model_path, image_path=image_path, folder_path=folder_path, threshold=threshold, save=save, output_dir=output_dir)
        
    else:
        print("无效的模式，请选择 'train', 'evaluate' 或 'inference'。")
        
    print("运行完成。")
    
            
def main():
    parser = argparse.ArgumentParser(description='TrashCan水下垃圾检测')
    parser.add_argument('--mode', type=str, help='运行模式: train, evaluate, inference', required=True)
    
    # 推理相关参数
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--folder', type=str, help='图片文件夹路径')
    parser.add_argument('--model', type=str, default=Config.BEST_MODEL_PATH,
                       help='模型路径')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='置信度阈值')
    parser.add_argument('--save', action='store_true', default=True,
                       help='是否保存结果')

    args = parser.parse_args()
    
    # 运行FasterRCNN
    run_fasterrcnn(mode=args.mode,
                   model_path=args.model,
                   image_path=args.image,
                   folder_path=args.folder,
                   threshold=args.threshold,
                   save=args.save)
    print("FasterRCNN运行结束。")

if __name__ == '__main__':
    main()
    print("程序结束。")

