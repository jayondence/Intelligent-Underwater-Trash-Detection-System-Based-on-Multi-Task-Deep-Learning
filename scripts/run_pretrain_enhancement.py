
from configs.enhancement_config import EnhancementConfig
from algorigm.dataset_loader.UIEB_loader import get_enhancement_dataloaders
from algorigm.models.Pretrain_enhancement_model.independent_enhancement_model import create_enhancement_model
from algorigm.train_engine.enhancement_trainer import EnhancementTrainer
from algorigm.evaluate_tool.enhancement_evaluate import SimpleEnhancementEvaluator
from algorigm.Inference.enhancement_inference import EnhancementInference
import os
import torch
import numpy as np
import argparse

import sys
import os

# 获取当前脚本的目录
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（上一级目录）
project_root = os.path.dirname(current_dir)
# 将项目根目录添加到Python路径
sys.path.insert(0, project_root)

class EnhancementPretrainer:

    def pretrain(self):
        """Pretrain function"""
        # Set random seeds
        torch.manual_seed(42)
        np.random.seed(42)
        
        # Create trainer and start training
        trainer = EnhancementTrainer()
        best_val_loss = trainer.train()
        
        print(f"\nEnhancement head pre-training completed, best validation loss: {best_val_loss:.6f}")
        print(f"Pre-trained weights saved, ready for initializing the enhancement head of multi-task model")
        
    def evaluate(self, weights_path=None, num_samples=5, single_image_path=None, output_path=None):
        """评估函数"""    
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
                if os.path.basename(weights_path) in pth_files:
                    weights_path = os.path.join(save_dir, os.path.basename(weights_path))
                else:
                    # 使用第一个找到的文件
                    weights_path = os.path.join(save_dir, pth_files[0])
                    print(f"⚠️ Using found weight file: {weights_path}")
        
        if not os.path.exists(weights_path):
            print(f"❌ Weight file not found: {weights_path}")
            print(f"Available weight files in {EnhancementConfig.ENHANCEMENT_SAVE_DIR}:")
            for f in os.listdir(EnhancementConfig.ENHANCEMENT_SAVE_DIR):
                if f.endswith('.pth'):
                    print(f"  - {f}")
            return
        
        print(f"Using weights: {weights_path}")
        
        # 创建评估器
        evaluator = SimpleEnhancementEvaluator(weights_path, output_dir=output_path)
        
        if evaluator.model is None:
            print("❌ Failed to load model")
            return
        
        if single_image_path:
            # 评估单张图像
            evaluator.evaluate_single_image(single_image_path, output_path)
        else:
            # 评估验证集
            avg_loss, losses = evaluator.evaluate_validation_set(num_samples=num_samples)
            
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
                    
    def inference(self, weights_path=None, input_path=None, output_path=None, mode='auto',
                      resize_output=None, image_extensions=None, test_only=False):
            """推理函数"""
            
            # 检查权重文件
            if not os.path.exists(weights_path):
                print(f"❌ Model weights not found: {weights_path}")
                
                # 尝试在默认目录中查找
                from configs.enhancement_config import EnhancementConfig
                checkpoint_dir = EnhancementConfig.ENHANCEMENT_SAVE_DIR
                
                if os.path.exists(checkpoint_dir):
                    print(f"\nAvailable weights in {checkpoint_dir}:")
                    for f in os.listdir(checkpoint_dir):
                        if f.endswith('.pth'):
                            print(f"  - {os.path.join(checkpoint_dir, f)}")
                
                return
            
            # 创建推理器
            print(f"Loading model from: {weights_path}")
            inferencer = EnhancementInference(weights_path)
            if inferencer.model is None:
                print("❌ Failed to load model")
                return
            # 测试模式
            if test_only:
                inferencer.test_model()
                return
            
            # 解析输出尺寸
            resize_output = None
            if resize_output is not None:
                try:
                    h, w = map(int, resize_output.split(','))
                    resize_output = (h, w)
                    print(f"Output size: {h}x{w}")
                except:
                    print(f"⚠️ Invalid resize format: {resize_output}, expected 'height,width'")
            
            # 解析图片扩展名
            extensions = [f".{ext.strip()}" for ext in image_extensions.split(',')]
            
            # 确定处理模式
            if mode == 'auto':
                if os.path.isdir(input_path):
                    mode = 'folder'
                elif os.path.isfile(input_path):
                    mode = 'single'
                else:
                    print(f"❌ Input path does not exist: {input_path}")
                    return
            
            # 执行处理
            if mode == 'single':
                # 单张图片处理
                inferencer.process_single(
                    input_path=input_path,
                    output_path=output_path,
                    resize_output=resize_output
                )
            
            elif mode == 'folder':
                # 文件夹批量处理
                if not os.path.isdir(input_path):
                    print(f"❌ Input is not a folder: {input_path}")
                    return
                
                # 确定输出文件夹
                if output_path is None:
                    # 自动创建输出文件夹
                    output_folder = os.path.join(input_path, "enhanced_results")
                else:
                    output_folder = output_path
                
                inferencer.process_folder(
                    input_folder=input_path,
                    output_folder=output_folder,
                    image_extensions=extensions,
                    resize_output=resize_output
                )
            
            print("\n✅ Inference completed!")
            
def Run_Pretrain_Enhancement(weights_path=None, num_samples=5, single_image_path=None, output_path=None,
                 input_path=None, mode=None, resize_output=None, image_extensions=None, test_only=False):
    
    # 创建预训练器实例
    pretrainer=EnhancementPretrainer()

    
    # 根据模式执行相应操作
    if mode== 'pretrain':
        pretrainer.pretrain()
        
    elif mode=='evaluate':
        evaluate_output_path = os.path.join(output_path, "evaluation_results") if output_path else None
        pretrainer.evaluate(
            weights_path=weights_path,
            num_samples=num_samples,
            single_image_path=single_image_path,
            output_path=evaluate_output_path
        )
        
    elif mode=='inference':
        inference_output_path = os.path.join(output_path, "inference_results") if output_path else None
        pretrainer.inference(
            weights_path=weights_path,
            input_path=input_path,
            output_path=inference_output_path,
            mode='auto',
            resize_output=resize_output,
            image_extensions=image_extensions,
            test_only=test_only
        )
    else:
        print(f"❌ Unknown mode: {mode}")
    
    print("\n✅ Process completed!")
    
def main():
    parser = argparse.ArgumentParser(description='Enhancement Model Pretraining and Inference')
    
    # 必须参数：模型权重
    parser.add_argument('--weights', type=str, required=True,
                       help='Path to model weights (complete model)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output image or folder path')
    # 模式选项
    parser.add_argument('--mode', type=str, 
                       choices=['pretrain', 'evaluate', 'inference'],
                       help='Processing mode: pretrain, evaluate, or inference')
    
    # 推理参数
    parser.add_argument('--input', type=str, required=True,
                       help='Input image or folder path')
    
    parser.add_argument('--resize', type=str, default=None,
                       help='Output size in format "height,width" (e.g., "480,640")')
    parser.add_argument('--ext', type=str, default='jpg,jpeg,png,bmp',
                       help='Image extensions for folder processing (comma separated)')
    
    # 评估参数
    parser.add_argument('--samples', type=int, default=5,
                       help='Number of samples to evaluate')
    parser.add_argument('--single', type=str, default=None,
                       help='Path to single image for evaluation (no reference)')
    
    # 其他选项
    parser.add_argument('--test', action='store_true',
                       help='Test model only, no processing')
    
    args = parser.parse_args()
    
    # 运行预训练增强流程
    Run_Pretrain_Enhancement(
        weights_path=args.weights,
        num_samples=args.samples,
        single_image_path=args.single,
        output_path=args.output,
        input_path=args.input,
        mode=args.mode,
        resize_output=args.resize,
        image_extensions=args.ext,
        test_only=args.test
    )
    
if __name__ == '__main__':
    main()
    print("\nAll done!")