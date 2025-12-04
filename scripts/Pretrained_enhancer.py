# scripts/train_enhancer_standalone.py
"""
增强头单独预训练脚本 - 集成训练和评估功能
按照计划书阶段一：让共享编码器与增强头学会"什么是好图像"
"""
import sys
import os

# 🌟 获取当前脚本所在的目录 (比如 .../scripts)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 🌟 获取上一级目录 (也就是项目根目录)
project_root = os.path.dirname(current_dir)
# 🌟 把根目录加入到 Python 的搜索路径中
sys.path.append(project_root) 

import torch
import yaml
import os
import argparse
from pathlib import Path

# 导入自定义模块
from model.models.Pretrained_enhance_model import StandaloneEnhancerModel
from dataloader.UIEB_dataloader import create_uieb_dataloaders
from engines.pretrained_enhance_trainer import EnhancerTrainer
from utils.weight_loader import EnhancerWeightLoader
from utils.evaluation import PretrainEnhancerEvaluator

def train_enhancer(config):
    """训练增强模型 - 保持原有训练逻辑"""
    # 2. 设置设备
    config['training']['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 3. 打印配置信息
    print("\n🔧 训练配置:")
    print(f"  设备: {config['training']['device']}")
    print(f"  数据路径: {config['data']['root_dir']}")
    print(f"  批大小: {config['training']['batch_size']}")
    print(f"  学习率: {config['training']['lr']}")
    print(f"  训练轮数: {config['training']['epochs']}")
    print(f"  保存目录: {config['training']['save_dir']}")
    
    print("\n🔧 模型配置:")
    print(f"  冻结层: {config['model']['freeze_stages']}")
    print(f"  适配器输出通道: {config['model']['adapter_out_channels']}")
    print(f"  增强器基础通道: {config['model']['enhancer_base_channels']}")
    
    # 4. 准备数据
    print("\n📊 准备数据加载器...")
    train_loader, val_loader = create_uieb_dataloaders(
        root_dir=config['data']['root_dir'],
        batch_size=config['training']['batch_size'],
        patch_size=config['data']['patch_size'],
        num_workers=config['data']['num_workers'],
        train_ratio=config['data']['train_ratio']
    )
    
    print(f"训练集: {len(train_loader.dataset)} 张图像")
    print(f"验证集: {len(val_loader.dataset)} 张图像")
    
    # 5. 初始化模型
    print("\n🚀 初始化模型...")
    model = StandaloneEnhancerModel(config['model'])
    
    # 6. 初始化训练器
    trainer_config = {
        **config['training'],
        **config['loss']
    }
    trainer = EnhancerTrainer(
        model, 
        train_loader, 
        val_loader, 
        trainer_config
    )
    
    # 7. 开始训练
    trainer.train()
    
    print("🎊 增强头预训练全部完成!")
    
    # 训练后自动评估（如果启用）
    if config['evaluation'].get('enabled', False):
        evaluate_after_training(config, trainer)


def evaluate_after_training(config, trainer):
    """
    训练后自动评估 - 使用修复后的评估器
    """
    print("\n" + "="*50)
    print("📊 开始训练后自动评估...")
    print("="*50)
    
    # 确定评估权重路径
    eval_config = config['evaluation']
    if not eval_config.get('weight_path'):
        weight_path = os.path.join(config['training']['save_dir'], 'enhancer_best.pth')
        eval_config['weight_path'] = weight_path
    
    # 重新加载模型进行独立评估
    eval_model = StandaloneEnhancerModel(config['model'])
    
    # 加载权重
    weight_loader = EnhancerWeightLoader(verbose=True)
    load_mode = eval_config.get('load_mode', 'auto')
    weight_loader.load_weights(eval_model, eval_config['weight_path'], load_mode)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    eval_model = eval_model.to(device)
    eval_model.eval()
    
    # 准备评估数据
    eval_batch_size = eval_config.get('batch_size', 8)
    _, eval_loader = create_uieb_dataloaders(
        root_dir=config['data']['root_dir'],
        batch_size=eval_batch_size,
        patch_size=config['data']['patch_size'],
        num_workers=config['data']['num_workers'],
        train_ratio=config['data']['train_ratio']
    )
    
    # 创建输出目录
    output_dir = Path(eval_config.get('output_dir', './results/enhancer_evaluation'))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 🆕 使用专用评估器
    evaluator = PretrainEnhancerEvaluator(eval_config)
    results = evaluator.evaluate(eval_model, eval_loader, output_dir)
    
    # 打印评估结果
    print("\n" + "="*50)
    print("📊 训练后评估结果")
    print("="*50)
    print(f"PSNR: {results['psnr_mean']:.2f} ± {results['psnr_std']:.2f} dB")
    print(f"SSIM: {results['ssim_mean']:.3f} ± {results['ssim_std']:.3f}")
    print(f"评估样本数: {results['num_samples']}")
    print("="*50)
    
    print(f"✅ 评估完成！结果保存至: {output_dir}")


def evaluate_enhancer(config):
    """独立评估增强模型 - 使用修复后的评估器"""
    print("🚀 开始独立模型评估...")
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 使用设备: {device}")
    
    # 检查权重路径
    eval_config = config['evaluation']
    weight_path = eval_config.get('weight_path')
    if not weight_path:
        raise ValueError("评估配置中必须指定 weight_path")
    
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"权重文件不存在: {weight_path}")
    
    # 初始化模型
    model = StandaloneEnhancerModel(config['model'])
    
    # 初始化权重加载器
    weight_loader = EnhancerWeightLoader(verbose=True)
    
    # 加载预训练权重
    load_mode = eval_config.get('load_mode', 'auto')
    weight_loader.load_weights(model, weight_path, load_mode)
    
    # 移动到设备并设置为评估模式
    model = model.to(device)
    model.eval()
    
    # 准备数据 - 🆕 修正：使用验证集而不是训练集
    print("📊 准备评估数据...")
    eval_batch_size = eval_config.get('batch_size', 8)
    _, val_loader = create_uieb_dataloaders(
        root_dir=config['data']['root_dir'],
        batch_size=eval_batch_size,
        patch_size=config['data']['patch_size'],
        num_workers=config['data']['num_workers'],
        train_ratio=config['data']['train_ratio']
    )
    
    print(f"   验证集样本: {len(val_loader.dataset)}")
    
    # 创建输出目录
    output_dir = Path(eval_config.get('output_dir', './results/enhancer_evaluation'))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 🆕 使用专用评估器 - 修正：传递正确的 dataloader
    evaluator = PretrainEnhancerEvaluator(eval_config)
    results = evaluator.evaluate(model, val_loader, output_dir)  # 🆕 修正：val_loader 而不是 weight_loader
    
    # 打印评估结果
    print("\n" + "="*50)
    print("📊 独立评估结果")
    print("="*50)
    print(f"PSNR: {results['psnr_mean']:.2f} ± {results['psnr_std']:.2f} dB")
    print(f"SSIM: {results['ssim_mean']:.3f} ± {results['ssim_std']:.3f}")
    print(f"评估样本数: {results['num_samples']}")
    print("="*50)
    
    print(f"✅ 评估完成！结果保存至: {output_dir}")

def _create_default_config(config_path):
    """创建默认的YAML配置文件"""
    import os
    
    default_config = {
        'data': {
            'root_dir': './dataset/UIEB-dataset',
            'patch_size': 256,
            'num_workers': 4,
            'train_ratio': 0.8
        },
        'model': {
            'freeze_stages': [3, 4],
            'adapter_out_channels': 256,
            'fusion_method': 'concat',
            'enhancer_base_channels': 32,
            'num_upsamples': 3,
            'use_residual': True
        },
        'training': {
            'batch_size': 16,
            'epochs': 100,
            'lr': 1e-4,
            'save_dir': './pretrained_weights',
            'save_interval': 10,
            'grad_clip': 1.0,
            'weight_decay': 1e-5
        },
        'loss': {
            'use_perceptual_loss': True,
            'perceptual_weight': 0.1
        },
        'evaluation': {
            'enabled': False,
            'weight_path': '',
            'load_mode': 'auto',
            'output_dir': './results/enhancer_evaluation',
            'batch_size': 8,
            'num_samples': 100,
            'num_visualize': 10
        }
    }
    
    # 创建配置目录
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    # 写入配置文件
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True, indent=2)
    
    print(f"📄 默认配置文件已创建: {config_path}")
    print("⚠ 请修改配置文件中的路径和参数后重新运行程序")


def main():
    """主函数 - 使用YAML配置文件"""
    import yaml
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='增强模型训练和评估')
    parser.add_argument('--mode', type=str, default='train_eval', 
                       choices=['train', 'eval', 'train_eval'],
                       help='运行模式: train(仅训练), eval(仅评估), train_eval(训练+评估)')
    parser.add_argument('--config', type=str, default='configs/enhancer_pretrain.yaml',
                       help='配置文件路径')
    
    args = parser.parse_args()
    
    # 1. 加载配置文件
    config_path = args.config
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        print(f"✅ 配置文件加载成功: {config_path}")
    except FileNotFoundError:
        print(f"❌ 配置文件不存在: {config_path}")
        print("📝 创建默认配置文件...")
        _create_default_config(config_path)
        return
    except Exception as e:
        print(f"❌ 配置文件加载失败: {e}")
        return
    
    # 根据模式执行相应功能
    if args.mode == 'train':
        train_enhancer(config)
    elif args.mode == 'eval':
        evaluate_enhancer(config)
    elif args.mode == 'train_eval':
        # 训练后自动评估
        config['evaluation']['enabled'] = True
        train_enhancer(config)


if __name__ == "__main__":  
    main()