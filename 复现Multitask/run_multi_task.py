import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from multi_task_trainer import MultiTaskTrainer
from enhancement_config import EnhancementConfig

# memory_optimizer.py
import torch
import gc

def optimize_memory():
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

def main():
    parser = argparse.ArgumentParser(description='多任务Faster R-CNN训练（支持预训练增强头）')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'test'], help='运行模式')
    parser.add_argument('--simple', action='store_true', 
                       help='使用简易增强头')
    parser.add_argument('--debug', action='store_true',
                   help='启用调试模式（使用微型数据集）')
    parser.add_argument('--epochs', type=int, default=None,
                       help='训练轮数（覆盖配置）')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='批量大小（覆盖配置）')
    
    # 新增：预训练增强头相关参数
    parser.add_argument('--pretrained-enhancement', type=str,
                       default=Config.PRETRAINED_ENHANCEMENT_PATH,
                       help='预训练增强头权重路径')
    
    args = parser.parse_args()
    
    # 覆盖配置参数
    if args.epochs is not None:
        Config.NUM_EPOCHS = args.epochs
        print(f"设置训练轮数为: {Config.NUM_EPOCHS}")
    
    if args.batch_size is not None:
        Config.BATCH_SIZE = args.batch_size
        print(f"设置批量大小为: {Config.BATCH_SIZE}")
    

    print("=" * 60)
    print("开始多任务训练（支持预训练增强头）")
    print("=" * 60)
        
    # 确定是否使用预训练权重
    use_pretrained = Config.USE_PRETRAINED_ENHANCEMENT and os.path.isfile(args.pretrained_enhancement)
    pretrained_enhancement_path= Config.PRETRAINED_ENHANCEMENT_PATH if use_pretrained else None
    if use_pretrained:
            print(f"使用预训练增强头权重: {Config.PRETRAINED_ENHANCEMENT_PATH}")
    else:
            print("不使用预训练增强头（随机初始化）")

    if args.debug:
            print("⚠️ 调试模式启用")
    debug_mode = args.debug

    # 优化内存
    optimize_memory()
            
    # 创建训练器
    trainer = MultiTaskTrainer(
            use_simple_enhancement=Config.USE_SIMPLE_ENHANCEMENT_HEAD,
            debug_mode=debug_mode,  # 设为True启用调试模式
            pretrained_enhancement_path=pretrained_enhancement_path # 传入预训练路径
        )
            
        # 开始训练
    best_mAP = trainer.train()
        
    print(f"\n训练完成！最佳mAP: {best_mAP:.4f}")


if __name__ == "__main__":
    main()