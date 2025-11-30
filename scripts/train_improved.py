import os, sys, traceback
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) # 根据文件位置调整到项目根
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
from pathlib import Path


from configs import get_config
from utils1.logging import setup_logging, get_logger
from data.multitask_dataset import MultiTaskDataset, multitask_collate
from engines.trainer import Trainer
from losses.multitask_loss import MultiTaskLoss
from utils1.training import create_optimizer_improved, create_scheduler_improved
from utils1.load_dataset import load_existing_data_config
from collections import Counter

def main():
    print("使用新的实验配置系统")
    configs = get_config(use_experiment_config=True, create_exp_dir=True)
    # 兼容两种返回格式：优先取 'experiment'，否则直接用根
    full_config = configs.get('experiment', configs)

    
    # 配置切片
    dataset_config = full_config.get('dataset', {})
    model_config = full_config.get('model', {})
    training_config = full_config.get('training', {})
    logging_config = full_config.get('logging', {})
    exp_meta = full_config.get('experiment', {})

    # 创建实验目录
    from utils1.experiment import ExperimentManager
    exp_manager = ExperimentManager()
    exp_dir = exp_manager.create_experiment(
        config=full_config,
        experiment_type='train',
        experiment_name=exp_meta.get('name', 'default_exp'),
        version=exp_meta.get('version', 'v0')
    )

    # 初始化日志系统
    setup_logging(exp_dir=exp_dir, level=logging.INFO)
    logger = get_logger('train_improved')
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
        num_workers = data_info.get('num_workers', 4)
        dl_train = DataLoader(
            ds_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
            collate_fn=multitask_collate,
            drop_last=False
        )
        dl_val = DataLoader(
            ds_val,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
            collate_fn=multitask_collate,
            drop_last=False
        )

        logger.info(f"训练集: {len(ds_train)} 样本, 验证集: {len(ds_val)} 样本")

        # 模型初始化
        logger.info("初始化模型...")
        # 从 training 节读取训练模式与增强器预训练路径
        training_mode = training_config.get('training_mode', 'simulate_pretrain')
        pretrained_path = training_config.get('pretrained_enhancer_path', None)
        if training_mode == 'load_pretrained' and pretrained_path:
            logger.info(f"增强器预训练权重路径: {pretrained_path}")

        # 统一使用 create_multitask_model（与 model.py 对齐）
        from models.multitask_model.model import create_multitask_model
        model = create_multitask_model(
            cfg=full_config,
            training_mode=training_mode,
            pretrained_path=pretrained_path
        ).to(device)

        # 损失函数
        criterion = MultiTaskLoss(cfg=full_config)

        # 解除包装并打印一些调试信息
        from utils1.training import unwrap_model
        print("[DEBUG] raw model type:", type(model))
        um = unwrap_model(model)
        print("[DEBUG] unwrapped model type:", type(um))
        print("[DEBUG] is nn.Module:", isinstance(um, nn.Module))
        print("[DEBUG] total params:", sum(p.numel() for p in um.parameters()))
        print("[DEBUG] trainable params:", sum(p.numel() for p in um.parameters() if p.requires_grad))
        for k in ["feature_provider", "det_head", "enhancer"]:
            v = getattr(um, k, None)
            n = sum(p.numel() for p in v.parameters()) if isinstance(v, nn.Module) else 0
            n_tr = sum(p.numel() for p in v.parameters() if p.requires_grad) if isinstance(v, nn.Module) else 0
            print(f"[DEBUG] has {k}?:", isinstance(v, nn.Module), "->", type(v), f" | params: {n} (trainable {n_tr})")

        # 说明：YOLOv7 预训练权重已由 Y7FeatureProvider 内部加载并（可选）冻结
        freeze_flag = (full_config.get('model', {}).get('backbone', {}).get('freeze', True))
        logger.info(f"[provider] Y7FeatureProvider freeze={freeze_flag}（可在 cfg.model.backbone.freeze 配置）")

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
        from utils1.checkpoint import CheckpointManager
        checkpoint_interval = logging_config.get('checkpoint_interval', 5)
        checkpoint_manager = CheckpointManager(
            ckpt_dir,
            checkpoint_interval=checkpoint_interval
        )

        # 训练循环
        logger.info("开始训练循环...")
        epochs = training_config.get('epochs', 2)
        best_loss = float('inf')

        for epoch in range(1, epochs + 1):
            logger.info(f"Epoch {epoch}/{epochs}")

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
            from utils1.experiment import ExperimentManager  # 确保在保存时可用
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
        logger = get_logger('train_improved')
        logger.error(f"训练过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    try:
        import utils1.logging as _ul
        print("DEBUG_TOP import utils.logging OK ->", getattr(_ul, 'file', None))
    except Exception as e:
        print("DEBUG_TOP import utils.logging FAILED:", e)
        traceback.print_exc()
    print("DEBUG train_improved top | __name__=", __name__, "cwd=", os.getcwd())
    print("DEBUG sys.path[0:5]=", sys.path[:5])
    main()