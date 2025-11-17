# scripts/train_improved.py - 添加调度器支持
"""改进的训练脚本 - 添加学习率调度器支持"""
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
from utils.training import create_optimizer_improved, create_scheduler_improved
from utils.load_dataset import load_existing_data_config

def main():
    # 使用新的统一配置系统
    print("使用新的实验配置系统")
    configs = get_config(use_experiment_config=True, create_exp_dir=True)  # 🎯 创建实验目录
    full_config = configs['experiment']
        
    # 🎯 正确获取配置部分
    dataset_config = full_config.get('dataset', {})
    model_config = full_config.get('model', {})
    training_config = full_config.get('training', {})
    logging_config = full_config.get('logging', {})

    
     # 🎯 创建训练实验目录
    from utils.experiment import ExperimentManager
    exp_manager = ExperimentManager()
    exp_dir = exp_manager.create_experiment(
        config=full_config,
        experiment_type='train',
        experiment_name=full_config['experiment']['name'],
        version=full_config['experiment']['version']
    )
    
    # 🎯 初始化日志系统
    setup_logging(exp_dir=exp_dir, level=logging.INFO)
    logger = get_logger('train_improved')
    
    logger.info(f"实验目录: {exp_dir}")
    logger.info(f"模型配置: {model_config.get('name', 'unknown')}")
    logger.info(f"类别数: {model_config.get('num_classes', 'unknown')}")
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")

    try:
        # 🎯 数据加载 - 保持原有逻辑
        logger.info("加载数据集...")
        data_info = load_existing_data_config()
        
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
        )
        
        # DataLoader
        batch_size = training_config.get('batch_size', 4)
        num_workers = data_info['num_workers']
        
        dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                             num_workers=num_workers, collate_fn=multitask_collate)
        dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, collate_fn=multitask_collate)
        
        logger.info(f"训练集: {len(ds_train)} 样本, 验证集: {len(ds_val)} 样本")
        
        # 🎯 模型初始化 - 传递完整配置
        logger.info("初始化模型...")
        
        # 从配置获取训练模式
        training_mode = full_config.get('training_mode', 'simulate_pretrain')
        pretrained_path = full_config.get('pretrained_enhancer_path', '')
        
        logger.info(f"训练模式: {training_mode}")
        if training_mode == 'load_pretrained' and pretrained_path:
            logger.info(f"预训练权重路径: {pretrained_path}")
        
        # 🎯 关键修改：传递完整配置而不是model_config
        from models.multitask_model.model import create_multitask_model
        model = create_multitask_model(
            cfg=full_config,  # 🎯 传递完整配置
            training_mode=training_mode,
            pretrained_path=pretrained_path
        )
        model.to(device)
        
        # 🎯 损失函数 - 传递完整配置
        criterion = MultiTaskLoss(cfg=full_config)  # 🎯 传递完整配置
        
        # 🎯 优化器
        optimizer = create_optimizer_improved(model, training_config)
        
        # 🎯 新增：学习率调度器
        scheduler = create_scheduler_improved(optimizer, training_config)
        
        # 🎯 训练器 - 传递调度器
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            log_interval=training_config.get('log_interval', 100),
            save_dir=str(exp_dir / 'checkpoints'),
            scheduler=scheduler  # 🎯 新增调度器参数
        )
        
        # 🎯 检查点管理器 - 使用配置的保存间隔
        from utils.checkpoint import CheckpointManager
        checkpoint_interval = logging_config.get('checkpoint_interval', 5)
        checkpoint_manager = CheckpointManager(
            exp_dir / 'checkpoints',
            checkpoint_interval=checkpoint_interval
        )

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
            
            # 🎯 新增：学习率调度器步进
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_stats['val_total_loss'])
                else:
                    scheduler.step()
                
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f"当前学习率: {current_lr:.6f}")
            
            # 保存最佳模型（与原有逻辑一致）
            val_loss = val_stats.get('val_total_loss', float('inf'))
            if val_loss < best_loss:
                best_loss = val_loss
                best_path = exp_dir / 'checkpoints' / "best_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict() if scheduler else None,
                    'train_stats': train_stats,
                    'val_stats': val_stats,
                    'best_loss': best_loss,
                    'config': full_config  # 🎯 保存配置信息
                }, best_path)
                logger.info(f"保存最佳模型: {best_path} (损失: {best_loss:.4f})")

            # 🎯 保存训练结果到实验管理
            exp_manager.save_training_result(exp_dir, epoch, train_stats, val_stats)

            # 🎯 使用检查点管理器保存模型（支持间隔保存）
            is_best = val_loss < best_loss
            checkpoint_manager.save_checkpoint(
                model, optimizer, epoch, 
                train_stats, val_stats,
                is_best=is_best,
                scheduler=scheduler,  # 🎯 保存调度器状态
                additional_info={
                    'experiment_dir': str(exp_dir),
                    'config': full_config  # 🎯 保存配置信息
                }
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