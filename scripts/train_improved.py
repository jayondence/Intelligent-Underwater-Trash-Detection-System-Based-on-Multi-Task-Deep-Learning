# scripts/train_improved.py - 更新导入部分
"""改进的训练脚本 - 使用绝对导入"""
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging

# 使用绝对导入（不再需要 sys.path.append）
from configs import get_config
from utils.logging import setup_logging, get_logger
from data.multitask_dataset import MultiTaskDataset, multitask_collate
from engines.trainer import Trainer
from losses.multitask_loss import MultiTaskLoss
from models import MultiTaskModel


def create_datasets_improved(dataset_config, training_config):
    """
    创建数据集的改进版本 - 保持与原有接口兼容
    """
    logger = get_logger(__name__)
    
    # 使用新的配置结构，但保持原有参数名
    input_size = tuple(dataset_config.get('input_size', [640, 640]))
    classes = dataset_config.get('classes', [])
    aug_config = dataset_config.get('augmentation', {})
    
    # 转换增强配置为原有格式
    aug_enabled = any([
        aug_config.get('horizontal_flip', False),
        aug_config.get('vertical_flip', False), 
        aug_config.get('rotation', {}).get('enabled', False),
        aug_config.get('color_jitter', {}).get('enabled', False)
    ])
    
    # 增强模式（保持原有逻辑）
    enh_mode = 'hist_eq'  # 默认值，与原有代码一致
    
    logger.info(f"创建数据集 - 尺寸: {input_size}, 类别数: {len(classes)}, 增强: {aug_enabled}")
    
    # 这里可以添加新的数据集创建逻辑，但保持接口不变
    # 目前先使用原有逻辑，后续可以逐步改进
    
    return None, None  # 占位符，实际实现需要根据你的数据加载逻辑

def create_optimizer_improved(model, training_config):
    """
    创建优化器的改进版本 - 支持更多选项但保持兼容
    """
    optim_config = training_config.get('optimizer', {})
    optim_type = optim_config.get('type', 'Adam').lower()
    lr = float(optim_config.get('lr', 0.001))
    
    logger = get_logger(__name__)
    
    # 支持更多优化器，但默认使用原有逻辑
    if optim_type == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=lr,
            weight_decay=float(optim_config.get('weight_decay', 0))
        )
    elif optim_type == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(optim_config.get('momentum', 0.9)),
            weight_decay=float(optim_config.get('weight_decay', 0))
        )
    else:
        # 回退到原有默认行为
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        logger.warning(f"未知优化器类型: {optim_type}, 使用默认Adam")
    
    logger.info(f"创建优化器 - 类型: {optim_type}, 学习率: {lr}")
    return optimizer

def load_existing_data_config():
    """
    兼容性函数：加载现有数据配置
    保持与原有 train_multitask.py 相同的数据加载逻辑
    """
    import json
    import yaml
    from pathlib import Path
    
    # 复制原有 train_multitask.py 中的数据加载逻辑
    cfg_path = 'configs/data.yaml'
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    dcfg = cfg.get('dataset', {})
    train_json, val_json = dcfg['train_path'], dcfg['val_path']
    train_root = dcfg.get('train_images_root') or dcfg.get('images_root', '')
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

    train_annotations, classes_from_json = build_annotations_from_coco(train_json)
    val_annotations, _ = build_annotations_from_coco(val_json)
    classes = cfg.get('classes') or classes_from_json or ['other']
    
    aug_cfg = cfg.get('augmentation', {})
    aug_enabled = bool(aug_cfg.get('enabled', False))
    enh_mode = cfg.get('enhancement', {}).get('mode', 'hist_eq')
    
    return {
        'train_annotations': train_annotations,
        'val_annotations': val_annotations,
        'train_root': train_root,
        'val_root': val_root,
        'input_size': input_size,
        'classes': classes,
        'aug_enabled': aug_enabled,
        'enh_mode': enh_mode,
        'num_workers': dcfg.get('num_workers', 4)
    }

def main():
    parser = argparse.ArgumentParser(description='改进的训练脚本 - 与原有脚本兼容')
    parser.add_argument('--use-old-config', action='store_true', 
                       help='使用新的实验配置系统')
    parser.add_argument('--old-config', type=str, default='configs/train.yaml',
                       help='训练配置文件路径（向后兼容）')
    args = parser.parse_args()
    
    # 🎯 关键兼容性设计：支持两种配置加载方式
    if args.use_old_config:
        # 保持与原有 train_multitask.py 相同的逻辑
        import yaml
        from pathlib import Path
        
        # 加载原有配置
        print("使用向后兼容的配置加载方式")
        train_cfg = yaml.safe_load(Path(args.config).read_text())
        data_cfg = yaml.safe_load(Path('configs/data.yaml').read_text())
        model_cfg = yaml.safe_load(Path('configs/model.yaml').read_text())
        
        training_config = train_cfg.get('training', {})
        dataset_config = data_cfg.get('dataset', {})
        model_config = model_cfg.get('model', {})
        
        full_config = {
            'experiment': {'name': 'backward_compatible', 'version': '1.0'},
            'dataset': dataset_config,
            'model': model_config,
            'training': training_config
        }
                
    else:
        # 使用新的统一配置系统
        print("使用新的实验配置系统")
        configs = get_config(use_experiment_config=True, create_exp_dir=False)  # 🎯 添加参数
        full_config = configs['experiment']
        
        dataset_config = configs['dataset']
        model_config = configs['model']
        training_config = configs['training']

    
    # 🎯 创建训练实验目录
    from utils.experiment import ExperimentManager
    exp_manager = ExperimentManager()
    exp_dir = exp_manager.create_experiment(
        config=full_config,
        experiment_type='train',  # 明确指定为训练实验
        experiment_name=full_config['experiment']['name'],
        version=full_config['experiment']['version']
    )
    
    # 🎯 初始化日志系统（日志文件将直接保存在实验目录下）
    setup_logging(exp_dir=exp_dir, level=logging.INFO)
    logger = get_logger('train_improved')
    
    logger.info(f"实验目录: {exp_dir}")
    logger.info(f"训练配置: {list(training_config.keys())}")
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    try:
        # 🎯 数据加载 - 保持与原有代码完全兼容
        logger.info("加载数据集...")
        data_info = load_existing_data_config()
        
        # 使用原有的数据集创建逻辑
        ds_train = MultiTaskDataset(
            annotations=data_info['train_annotations'],
            img_root=data_info['train_root'],
            input_size=data_info['input_size'],
            classes=data_info['classes'],
            aug=data_info['aug_enabled'],
            enh_mode=data_info['enh_mode']
        )
        
        ds_val = MultiTaskDataset(
            annotations=data_info['val_annotations'], 
            img_root=data_info['val_root'],
            input_size=data_info['input_size'],
            classes=data_info['classes'],
            aug=False,
            enh_mode=data_info['enh_mode'],
            num_samples=8  # 与原有代码一致
        )
        
        # DataLoader - 保持原有参数
        batch_size = training_config.get('batch_size', 2)
        num_workers = data_info['num_workers']
        
        dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, collate_fn=multitask_collate)
        dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=multitask_collate)
        
        logger.info(f"训练集: {len(ds_train)} 样本, 验证集: {len(ds_val)} 样本")
        
        # 🎯 模型初始化 - 保持兼容
        logger.info("初始化模型...")
        model = MultiTaskModel(cfg=model_config)
        model.to(device)
        
        # 🎯 优化器 - 使用改进版本但保持兼容
        optimizer = create_optimizer_improved(model, training_config)
        
        # 🎯 损失函数 - 保持原有接口
        criterion = MultiTaskLoss(cfg=model_config)
        
        # 🎯 训练器 - 使用原有Trainer类（后续可以增强）
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            log_interval=training_config.get('log_interval', 100),
            save_dir=str(exp_dir / 'checkpoints')  # 使用实验目录
        )
        
        # 🎯 检查点管理器
        from utils.checkpoint import CheckpointManager
        checkpoint_manager = CheckpointManager(exp_dir / 'checkpoints')

        # 🎯 训练循环 - 保持原有逻辑
        logger.info("开始训练循环...")
        epochs = training_config.get('epochs', 2)
        best_loss = float('inf')
        
        for epoch in range(1, epochs + 1):
            logger.info(f"Epoch {epoch}/{epochs}")
            
            # 训练和验证
            train_stats = trainer.train_epoch(dl_train, epoch, log_interval=100)
            val_stats = trainer.validate_epoch(dl_val, epoch)
            
            logger.info(f"Epoch {epoch}: 训练损失 {train_stats['epoch_total_loss']:.4f}, "
                       f"验证损失 {val_stats['val_total_loss']:.4f}")
            
            # 保存最佳模型（与原有逻辑一致）
            val_loss = val_stats.get('val_total_loss', float('inf'))
            if val_loss < best_loss:
                best_loss = val_loss
                best_path = exp_dir / 'checkpoints' / "best_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'train_stats': train_stats,
                    'val_stats': val_stats,
                    'best_loss': best_loss
                }, best_path)
                logger.info(f"保存最佳模型: {best_path} (损失: {best_loss:.4f})")

            # 🎯 保存训练结果到实验管理
            exp_manager.save_training_result(exp_dir, epoch, train_stats, val_stats)

            # 🎯 使用检查点管理器保存模型
            is_best = val_loss < best_loss
            checkpoint_manager.save_checkpoint(
                model, optimizer, epoch, 
                train_stats, val_stats,
                is_best=is_best,
                additional_info={'experiment_dir': str(exp_dir)}
            )
        
        logger.info("训练完成!")
        
        # 保存训练曲线到visualizations目录
        trainer.plot_training_curves(save_path=exp_dir / 'visualizations' / 'training_curves.png')
        logger.info(f"训练曲线已保存: {exp_dir / 'visualizations' / 'training_curves.png'}")
        
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        raise

if __name__ == '__main__':
    main()