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
from algorigm.train_engine.multi_task_trainer import MultiTaskTrainer
from algorigm.evaluate_tool.multi_task_evaluate import main as MultiTaskEvaluation
from algorigm.Inference.multi_task_inference import MultiTaskInferencer
from pathlib import Path
import torch
import gc

class MultitaskRunner:
    """多任务运行器"""
      
    def train(self,debug=False,epochs=None,batch_size=None,pretrained_enhancement=None):
            # 覆盖配置参数
            if epochs is not None:
                Config.NUM_EPOCHS = epochs
                print(f"设置训练轮数为: {Config.NUM_EPOCHS}")
            
            if batch_size is not None:
                Config.BATCH_SIZE = batch_size
                print(f"设置批量大小为: {Config.BATCH_SIZE}")
            

            print("=" * 60)
            print("开始多任务训练（支持预训练增强头）")
            print("=" * 60)
                
            # 确定是否使用预训练权重
            use_pretrained = Config.USE_PRETRAINED_ENHANCEMENT and os.path.isfile(pretrained_enhancement)
            pretrained_enhancement_path= Config.PRETRAINED_ENHANCEMENT_PATH if use_pretrained else None
            if use_pretrained:
                    print(f"使用预训练增强头权重: {Config.PRETRAINED_ENHANCEMENT_PATH}")
            else:
                    print("不使用预训练增强头（随机初始化）")

            if debug:
                    print("⚠️ 调试模式启用")
            debug_mode = debug
            
            # 优化内存
            self.optimize_memory()
                    
            # 创建训练器
            trainer = MultiTaskTrainer(
                    use_simple_enhancement=Config.USE_SIMPLE_ENHANCEMENT_HEAD,
                    debug_mode=debug_mode,  # 设为True启用调试模式
                    pretrained_enhancement_path=pretrained_enhancement_path # 传入预训练路径
                )
                    
                # 开始训练
            best_mAP = trainer.train()
                
            print(f"\n训练完成！最佳mAP: {best_mAP:.4f}")
            
    def evaluate(self, model_path=None, save_dir="./results/multi_task_evaluation"):
            """多任务模型评估"""
            MultiTaskEvaluation(model_path=model_path, save_dir=save_dir)
            
    def inference(self,image=None,folder=None,model=None,mode='both',threshold=0.5,save=False,show=False,output_path=None):
        """主函数"""
        
        # 检查模型是否存在
        if not os.path.exists(model):
            print(f"模型文件 {model} 不存在")
            print("请先训练多任务模型: python multi_task_trainer.py")
            return
        
        # 创建推理器
        inferencer = MultiTaskInferencer(model, mode=mode)
        
        # 处理单张图片
        if image:
            if os.path.exists(image):
                print(f"\n处理单张图片: {image}")
                result = inferencer.inference_single(image, threshold)
                
                if save:
                    base_name = os.path.splitext(os.path.basename(image))[0]
                    inferencer.save_results(result, base_name, output_dir=output_path)
                
                if show:
                    inferencer.visualize_result(result, show=True)
            else:
                print(f"图片不存在: {image}")
        
        # 处理文件夹
        elif folder:
            if os.path.exists(folder):
                # 获取所有图片文件
                image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
                image_paths = []
                for ext in image_extensions:
                    image_paths.extend(list(Path(folder).glob(f'*{ext}')))
                
                if len(image_paths) == 0:
                    print(f"在 {folder} 中未找到图片文件")
                    return
                
                print(f"找到 {len(image_paths)} 张图片")
                
                # 批量处理（限制前20张）
                image_paths = image_paths[:20]
                image_paths = [str(p) for p in image_paths]  # 将 Path 对象转换为字符串
                results = inferencer.inference_batch(image_paths, threshold)
                
                # 保存结果
                if save:
                    for res in results:
                        base_name = os.path.splitext(os.path.basename(res['image_path']))[0]
                        inferencer.save_results(res['result'], base_name, output_dir=output_path)
                
                # 显示第一张图片的结果
                if show and len(results) > 0:
                    inferencer.visualize_result(results[0]['result'], show=True)
            else:
                print(f"文件夹不存在: {folder}")
        
        else:
            print("请指定 --image 或 --folder 参数")
            print("\n使用示例:")
            print("  单张图片推理: python multi_task_inference.py --image test.jpg")
            print("  批量图片推理: python multi_task_inference.py --folder test_images/")
            print("  只进行检测: python multi_task_inference.py --image test.jpg --mode detection_only")
            print("  只进行增强: python multi_task_inference.py --image test.jpg --mode enhancement_only")
            print("  保存结果: python multi_task_inference.py --image test.jpg --save")
            print("  显示结果: python multi_task_inference.py --image test.jpg --show")
    
    def optimize_memory(self):
            """内存优化函数"""
            print("执行内存优化...")
            
            # 清理Python垃圾
            gc.collect()
            
            if torch.cuda.is_available():
                # 清理GPU缓存
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                
                # 设置内存分配策略
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                
                print(f"GPU内存已清理: {torch.cuda.memory_allocated()/1e9:.2f}GB / {torch.cuda.get_device_properties(0).total_memory/1e9:.2f}GB")
            
            return True

def run_multitask_model(action='inference',model=None,debug=False,epochs=None,batch_size=None,pretrained_enhancement=None,simple=False,
                        save_dir=None,image=None,folder=None,mode='both',threshold=0.5,save=False,show=False,output_path=None):
    """运行多任务模型脚本的主函数"""
    
    # 创建运行器
    runner = MultitaskRunner()
    
    # 执行对应操作
    if action == 'train':
        runner.train(debug=debug,
                     epochs=epochs,
                     batch_size=batch_size,
                     pretrained_enhancement=pretrained_enhancement)
        
    elif action == 'evaluate':
        runner.evaluate(model_path=model, save_dir=save_dir)
        
    elif action == 'inference':
        runner.inference(image=image,
                         folder=folder,
                         model=model,
                         mode=mode,
                         threshold=threshold,
                         save=save,
                         show=show,
                         output_path=output_path)
    else:
        print("无效的操作选项，请选择 'train'、'evaluate' 或 'inference'。")
    
    print("多任务模型运行结束。")
    
        
def main():
    parser = argparse.ArgumentParser(description='多任务模型推理')
    
    # 模式选择
    parser.add_argument('--action', type=str,
                       choices=['train', 'evaluate', 'inference'],
                       help='运行模式：train（训练），evaluate（评估），inference（推理）')
    
    # 训练参数
    parser.add_argument('--simple', action='store_true', 
                       help='使用简易增强头')
    parser.add_argument('--debug', action='store_true',
                   help='启用调试模式（使用微型数据集）')
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数（覆盖配置）')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='批量大小（覆盖配置）')
    parser.add_argument('--pretrained-enhancement', type=str,
                       default=Config.PRETRAINED_ENHANCEMENT_PATH,
                       help='预训练增强头权重路径')
    
    # 推理参数
    parser.add_argument('--image', type=str, help='单张图片路径')
    parser.add_argument('--folder', type=str, help='图片文件夹路径')
    parser.add_argument('--model', type=str, default=Config.MULTI_TASK_BEST_MODEL_PATH,
                       help='多任务模型路径')
    parser.add_argument('--mode', type=str, default='detection_only',
                       choices=['detection_only', 'enhancement_only', 'both'],
                       help='推理模式')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='检测置信度阈值')
    parser.add_argument('--save', action='store_true',default=True,
                       help='是否保存结果')
    parser.add_argument('--show', action='store_true',
                       help='是否显示结果')
    parser.add_argument('--save_dir',type=str,help='评估保存路径')
    parser.add_argument('--output',type=str,help='推理输出路径')
    
    args = parser.parse_args()
    
    # 运行多任务模型
    run_multitask_model(action=args.action, 
                        debug=args.debug,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        pretrained_enhancement=args.pretrained_enhancement,
                        image=args.image,
                        folder=args.folder,
                        model=args.model,
                        mode=args.mode,
                        threshold=args.threshold,
                        save=args.save,
                        show=args.show,
                        output_path=args.output,
                        save_dir=args.save_dir
                        )
    
    print("多任务模型脚本运行结束。")
    
    
    