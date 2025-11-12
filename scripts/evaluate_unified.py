# scripts/evaluate_unified.py - 更新导入部分  
"""统一的评估脚本 - 使用绝对导入"""
import argparse
import json
import torch
from torch.utils.data import DataLoader
import logging

# 使用绝对导入
from configs import get_config
from utils.logging import setup_logging, get_logger
from utils.evaluation import evaluate_detection, evaluate_enhancement
from data.multitask_dataset import MultiTaskDataset, multitask_collate
from models.multitask_model import MultiTaskModel
from pathlib import Path
import yaml

def load_existing_data_config():
    """
    兼容性函数：加载现有数据配置
    与训练脚本保持一致的数据加载逻辑
    """
    import json
    import yaml
    from pathlib import Path
    
    # 复制原有数据加载逻辑
    cfg_path = 'configs/data.yaml'
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    dcfg = cfg.get('dataset', {})
    val_json = dcfg['val_path']
    val_root = dcfg.get('val_images_root') or dcfg.get('images_root', '')
    input_size = tuple(dcfg.get('input_size', [640, 640]))
    
    def build_annotations_from_coco(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            coco = json.load(f)
            id_to_name = {c['id']: c.get('name', str(c['id'])) for c in coco.get('categories', [])}
            classes = [c.get('name', str(c['id'])) for c in coco.get('categories', [])]
            img_items = {}
            for img in coco.get('images', []):
                file_name = img.get('file_name')
                img_items[img['id']] = {'image_path': file_name, 'annotations': []}
            for ann in coco.get('annotations', []):
                img_id = ann['image_id']
                if img_id not in img_items:
                    continue
                bbox = ann['bbox']
                cat_name = id_to_name.get(ann['category_id'], 'other')
                img_items[img_id]['annotations'].append({
                    'bbox': bbox, 'category': cat_name, 'format': 'coco'
                })
            return list(img_items.values()), classes

    val_annotations, classes_from_json = build_annotations_from_coco(val_json)
    classes = cfg.get('classes') or classes_from_json or ['other']
    
    enh_mode = cfg.get('enhancement', {}).get('mode', 'hist_eq')
    
    return {
        'val_annotations': val_annotations,
        'val_root': val_root,
        'input_size': input_size,
        'classes': classes,
        'enh_mode': enh_mode,
        'num_workers': dcfg.get('num_workers', 4)
    }


def main():
    parser = argparse.ArgumentParser(description='统一评估脚本 - 检测和增强评估')
    parser.add_argument('--model_ckpt', type=str, required=True, help='模型权重文件路径')
    parser.add_argument('--eval-name', type=str, help='评估实验名称，如不指定则使用配置文件中的实验名')
    parser.add_argument('--eval-mode', choices=['detection', 'enhancement', 'both'], 
                       default='both', help='评估模式')
    parser.add_argument('--num-samples', type=int, default=50, help='评估样本数量')
    args = parser.parse_args()
    
    # 🎯 配置加载
    configs = get_config(use_experiment_config=True, create_exp_dir=False)
    full_config = configs['experiment']  # 这个就是配置文件中的 experiment 部分
    eval_config = configs['evaluation']
    model_config = configs['model']
    
    # 🎯 从统一配置文件中获取实验名称
    experiment_config = full_config.get('experiment', {})
    experiment_name = experiment_config.get('name', 'default_experiment')
    
    # 🎯 设置评估实验名称
    if args.eval_name:
        experiment_name = args.eval_name  # 如果用户指定了名称，就使用它
    
    # 🎯 创建评估实验目录
    from utils.experiment import ExperimentManager
    exp_manager = ExperimentManager()
    
    # 创建评估配置
    eval_full_config = {
        'experiment': {
            'name': experiment_name,
            'version': '1.0',
            'description': f'模型评估: {args.model_ckpt}',
            'eval_mode': args.eval_mode,
            'model_checkpoint': args.model_ckpt
        },
        'evaluation': eval_config,
        'model': model_config
    }
    
    exp_dir = exp_manager.create_experiment(
        config=eval_full_config,
        experiment_type='eval',
        experiment_name=experiment_name,
        version='1.0'
    )
    
    # 🎯 初始化日志系统
    setup_logging(exp_dir=exp_dir, level=logging.INFO)
    logger = get_logger('evaluate_unified')
    
    logger.info(f"评估目录: {exp_dir}")
    logger.info(f"实验名称: {experiment_name}")
    logger.info(f"评估模式: {args.eval_mode}")
    logger.info(f"模型文件: {args.model_ckpt}")
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 检查模型文件
    if not Path(args.model_ckpt).exists():
        logger.error(f"模型文件不存在: {args.model_ckpt}")
        return
    
    try:
        # 🎯 数据加载 - 保持与训练脚本兼容
        logger.info("加载验证数据集...")
        data_info = load_existing_data_config()
        
        ds_val = MultiTaskDataset(
            annotations=data_info['val_annotations'],
            img_root=data_info['val_root'],
            input_size=data_info['input_size'],
            classes=data_info['classes'],
            aug=False,
            enh_mode=data_info['enh_mode'],
            num_samples=args.num_samples
        )
        
        batch_size = eval_config.get('evaluation', {}).get('batch_size', 2)
        num_workers = data_info['num_workers']
        
        dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=multitask_collate)
        
        logger.info(f"验证集: {len(ds_val)} 样本")
        
        # 🎯 模型加载 - 保持兼容
        logger.info("加载模型...")
        model = MultiTaskModel(cfg=model_config)
        model.to(device)
        
        # 加载权重（宽松模式）
        ckpt = torch.load(args.model_ckpt, map_location=device)
        if 'model_state' in ckpt:
            model_state = ckpt['model_state']
        else:
            model_state = ckpt
        
        try:
            model.load_state_dict(model_state, strict=False)
            logger.info("模型权重加载成功（宽松模式）")
        except Exception as e:
            logger.error(f"权重加载失败: {e}")
            return
        
        # 🎯 执行评估
        all_results = {}
        
        # 检测评估
        if args.eval_mode in ['detection', 'both']:
            logger.info("开始检测评估...")
            det_results = evaluate_detection(
                model, dl_val, eval_config, exp_dir
            )
            all_results['detection'] = det_results
            
            # 输出检测结果
            logger.info("\n=== 检测评估结果 ===")
            for key, value in det_results.items():
                if isinstance(value, float):
                    logger.info(f"{key}: {value:.4f}")
                else:
                    logger.info(f"{key}: {value}")
        
        # 增强评估  
        if args.eval_mode in ['enhancement', 'both']:
            logger.info("开始增强评估...")
            enh_results = evaluate_enhancement(
                model, dl_val, eval_config, exp_dir
            )
            all_results['enhancement'] = enh_results
            
            # 输出增强结果
            logger.info("\n=== 增强评估结果 ===")
            logger.info(f"平均 PSNR: {enh_results['psnr_mean']:.2f} ± {enh_results['psnr_std']:.2f}")
            logger.info(f"平均 SSIM: {enh_results['ssim_mean']:.3f} ± {enh_results['ssim_std']:.3f}")
            logger.info(f"评估样本数: {enh_results['num_samples']}")
        
        # 🎯 保存完整结果到evaluations目录
        result_file = exp_dir / 'evaluations' / 'evaluation_results.json'
        with open(result_file, 'w') as f:
            json.dump({
                'evaluation_mode': args.eval_mode,
                'model_checkpoint': args.model_ckpt,
                'results': all_results,
                'config_used': {
                    'evaluation': eval_config,
                    'model': model_config
                }
            }, f, indent=2)
        
        logger.info(f"评估完成! 结果保存到: {result_file}")
        
        # 🎯 如果评估了both，提供综合报告
        if args.eval_mode == 'both':
            logger.info("\n=== 综合评估报告 ===")
            if 'detection' in all_results and 'enhancement' in all_results:
                det = all_results['detection']
                enh = all_results['enhancement']
                
                logger.info(f"检测性能: Precision={det['precision']:.3f}, Recall={det['recall']:.3f}")
                logger.info(f"增强性能: PSNR={enh['psnr_mean']:.2f}, SSIM={enh['ssim_mean']:.3f}")
                logger.info(f"总体样本数: {enh['num_samples']}")
        
        # 🎯 生成综合可视化报告
        logger.info("生成综合可视化报告...")
        generate_comprehensive_report(all_results, exp_dir / "visualizations")
        
    except Exception as e:
        logger.error(f"评估过程中出现错误: {e}")
        raise

def generate_comprehensive_report(results: dict, output_dir: Path):
    """生成综合评估报告图表"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger('comprehensive_report')
    
    try:
        # 创建综合性能图表
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle('Comprehensive Model Evaluation Report', fontsize=16, fontweight='bold')
        
        # 检测性能图表
        if 'detection' in results:
            det_metrics = results['detection']
            det_data = {
                'Precision': det_metrics['precision'],
                'Recall': det_metrics['recall'],
                'F1-Score': det_metrics['f1_score'],
                'AP': det_metrics['AP']
            }
            
            bars = axes[0].bar(det_data.keys(), det_data.values(), 
                              color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
            axes[0].set_title('Detection Performance')
            axes[0].set_ylabel('Score')
            axes[0].set_ylim(0, 1)
            
            # 在条形上添加数值
            for bar, value in zip(bars, det_data.values()):
                axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')
        
        # 增强性能图表
        if 'enhancement' in results:
            enh_metrics = results['enhancement']
            enh_data = {
                'PSNR': enh_metrics['psnr_mean'],
                'SSIM': enh_metrics['ssim_mean']
            }
            
            bars = axes[1].bar(enh_data.keys(), enh_data.values(),
                              color=['#9b59b6', '#1abc9c'])
            axes[1].set_title('Enhancement Performance')
            axes[1].set_ylabel('Score')
            
            # 在条形上添加数值
            for bar, value in zip(bars, enh_data.values()):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        report_path = output_dir / "comprehensive_report.png"
        plt.savefig(report_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"综合评估报告保存到: {report_path}")
        
    except Exception as e:
        logger.error(f"生成综合报告时出错: {e}")

if __name__ == '__main__':
    main()