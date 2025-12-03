import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging

from utils.config_loader import get_config
from utils.logger import setup_logging, get_logger
from engines.multitask_trainer import Trainer
from losses.multitask_loss import MultiTaskLoss
from utils.training import create_optimizer_improved, create_scheduler_improved,setup_training_phases
from utils.load_dataset import load_TrashCan_dataset
from pathlib import Path

def main():
    print("使用新的实验配置系统")
    configs = get_config(use_experiment_config=True, create_exp_dir=True)
    # 兼容两种返回格式：优先取 'experiment'，否则直接用根
    full_config = configs.get('experiment', configs)

    # 配置切片
    model_config = full_config.get('model', {})
    training_config = full_config.get('training', {})
    logging_config = full_config.get('logging', {})
    exp_meta = full_config.get('experiment', {})

    # 创建实验目录
    from utils.experiment import ExperimentManager
    exp_manager = ExperimentManager()
    exp_dir = exp_manager.create_experiment(
        config=full_config,
        experiment_type='train',
        experiment_name=exp_meta.get('name', 'default_exp'),
        version=exp_meta.get('version', 'v0')
    )

    # 初始化日志系统
    setup_logging(exp_dir=exp_dir, level=logging.INFO)
    logger = get_logger('Train_Multitask_model')
    logger.info(f"实验目录: {exp_dir}")
    logger.info(f"类别数: {model_config.get('num_classes', 'unknown')}")
    logger.info("模型输入应为 [0,1] 浮点，增强分支会与原图做残差融合；如有标准化，请在进入模型前反标准化或在损失前反标准化。")

    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    logger.info(f"使用设备: {device}")

    try:
        # 数据加载
        logger.info("加载数据集...")
        
        # 加载数据集
        dl_train, dl_val,ds_train,ds_val= load_TrashCan_dataset(training_config=training_config)

        logger.info(f"训练集: {len(ds_train)} 样本, 验证集: {len(ds_val)} 样本")

        # 模型初始化
        logger.info("初始化模型...")

        # 从 model/enhancer 节读取增强器预训练路径
        enhancer_pretrained_weight = model_config.get('enhancer', None)
        pretrained_path = enhancer_pretrained_weight.get('pretrained_enhancer_path', None)
        if pretrained_path:
            logger.info(f"增强器预训练权重路径: {pretrained_path}")
        else:
            logger.info("未指定增强器预训练权重路径，增强器将随机初始化。")

        # 统一使用 create_multitask_model（与前面 model.py 对齐）
        from model.models.Multitask_model import create_multitask_model
        model = create_multitask_model(
            cfg=full_config,
            Enhancer_pretrained_path=pretrained_path
        ).to(device)
                
        # 损失函数
        criterion = MultiTaskLoss(cfg=full_config)
 
        # 优化器与调度器
        optimizer = create_optimizer_improved(model, training_config)
        scheduler = create_scheduler_improved(optimizer, training_config)

        # 训练器
        ckpt_dir = Path(exp_dir) / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            log_interval=training_config.get('log_interval', 100),
            save_dir=str(ckpt_dir),
            scheduler=scheduler
        )

        # 检查点管理
        from utils.checkpoint import CheckpointManager
        checkpoint_interval = logging_config.get('checkpoint_interval', 5)
        checkpoint_manager = CheckpointManager(
            ckpt_dir,
            checkpoint_interval=checkpoint_interval
        )

        # 训练循环
        logger.info("开始训练循环...")
        epochs = training_config.get('epochs', 50)
        best_loss = float('inf')
        
        # 设置训练阶段
        phase_manager = setup_training_phases(training_config)
        
        for epoch in range(1, epochs + 1):
            # 阶段切换检查
            if phase_manager and phase_manager['stages']:
                current_stage_idx = phase_manager['current_stage']
                current_stage = phase_manager['stages'][current_stage_idx]
                phase_elapsed = epoch - phase_manager['stage_start_epoch']
                
                # 检查是否需要切换到下一阶段
                if phase_elapsed >= current_stage['epochs'] and current_stage_idx < len(phase_manager['stages']) - 1:
                    # 切换到下一阶段
                    phase_manager['current_stage'] += 1
                    phase_manager['stage_start_epoch'] = epoch
                    next_stage = phase_manager['stages'][phase_manager['current_stage']]
                    
                    logger.info(f"切换到训练阶段: {next_stage['name']}")
                    logger.info(f"阶段描述: {next_stage['description']}")
                    
                    # 更新训练配置中的当前阶段信息
                    training_config['current_training_stage'] = phase_manager['current_stage']
                    
                    # 重新创建优化器以应用新的冻结策略
                    optimizer = create_optimizer_improved(model, training_config)
                    trainer.optimizer = optimizer

            train_stats = trainer.train_epoch(dl_train, epoch, log_interval=training_config.get('log_interval', 100))
            val_stats = trainer.validate_epoch(dl_val, epoch)

            tr_loss = float(train_stats.get('epoch_total_loss', 0.0))
            va_loss = float(val_stats.get('val_total_loss', 0.0))
            logger.info(f"Epoch {epoch}: 训练损失 {tr_loss:.4f}, 验证损失 {va_loss:.4f}")

            # 调度器步进
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(va_loss)
                else:
                    scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f"当前学习率: {current_lr:.6f}")

            # 保存最佳
            if va_loss < best_loss:
                best_loss = va_loss
                best_path = ckpt_dir / "best_model.pth"
                torch.save({
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': scheduler.state_dict() if scheduler else None,
                    'train_stats': train_stats,
                    'val_stats': val_stats,
                    'best_loss': best_loss,
                    'config': full_config
                }, best_path)
                logger.info(f"保存最佳模型: {best_path} (损失: {best_loss:.4f})")

            # 保存日志与检查点
            exp_manager.save_training_result(exp_dir, epoch, train_stats, val_stats)
            checkpoint_manager.save_checkpoint(
                model, optimizer, epoch,
                train_stats, val_stats,
                is_best=(va_loss <= best_loss),
                scheduler=scheduler,
                additional_info={
                    'experiment_dir': str(exp_dir),
                    'config': full_config
                }
            )

        logger.info("训练完成!")
        
        # 训练曲线
        vis_dir = (Path(exp_dir) / 'visualizations')
        vis_dir.mkdir(parents=True, exist_ok=True)
        trainer.plot_training_curves(save_path=vis_dir / 'training_curves.png')
        logger.info(f"训练曲线已保存: {vis_dir / 'training_curves.png'}")

    except Exception as e:
        logger = get_logger('Train_Multitask')
        logger.error(f"训练过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()