# Train_standalone_detector.py
import sys
import os
import argparse
import torch
import numpy as np
import json
from pathlib import Path
import logging

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from model.models.Standalone_detector_model import create_multitask_detector
from dataloader.standalone_detector_dataloader import create_detection_dataloaders
from engines.standalone_detector_trainer import DetectionTrainer
from utils.evaluation import DetectionEvaluator, generate_comprehensive_report
from utils.config_loader import ConfigManager
from utils.logger import setup_logging, get_logger
from utils.checkpoint import CheckpointManager
from utils.training import create_optimizer_improved, create_scheduler_improved

# ==========================================
# 🟢 评估适配器
# ==========================================
class EvalAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        
        # 评估器只认 'detector_head'，我们手动把你的 'detection_head' 指给它
        if hasattr(model, 'detection_head'):
            self.detector_head = model.detection_head
    
    def forward(self, x, training_mode=False):
        if self.training:
            self.model.eval()
        results = self.model(x)
        return {'detections': results}
    
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.model, name)

def main():
    parser = argparse.ArgumentParser(description="纯检测模型训练 - 重构数据加载版本")
    parser.add_argument('--config', type=str, default='configs/detection_baseline.yaml')
    parser.add_argument('--resume', type=str, default=None, help='从检查点恢复训练')
    args = parser.parse_args()

    # 1. 配置与日志
    config_manager = ConfigManager()
    cfg = config_manager.load_and_merge_configs(experiment_config_path=args.config)
    
    # 配置补全
    if 'optimizer' not in cfg['training']:
        cfg['training']['optimizer'] = {
            'type': 'SGD', 
            'lr': cfg['training']['lr'], 
            'momentum': 0.9, 
            'weight_decay': 0.0005
        }
    if 'version' not in cfg['experiment']: 
        cfg['experiment']['version'] = 'baseline_v1'

    exp_dir = config_manager.setup_experiment_directory()
    logger = setup_logging(exp_dir=exp_dir)
    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else "cpu")
    
    logger.info(f"🚀 纯检测模型训练启动: {exp_dir}")
    logger.info(f"📊 类别数: {cfg['model']['num_classes']}")
    logger.info(f"🖥️  使用设备: {device}")

    # 2. 数据准备 - 复用多任务数据集逻辑
    logger.info("📂 加载数据集...")
    train_loader, val_loader, train_dataset, val_dataset = create_detection_dataloaders(
        training_config=cfg['training']
    )
    
    logger.info(f"📈 训练集: {len(train_dataset)} 样本")
    logger.info(f"📊 验证集: {len(val_dataset)} 样本")
    logger.info(f"🎯 类别列表: {train_dataset.classes}")

    # 3. 模型初始化
    logger.info("🤖 初始化模型...")
    model = create_multitask_detector(cfg['model']['num_classes']).to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"📊 模型参数: 总计 {total_params:,}，可训练 {trainable_params:,}")

    # 4. 优化器与训练器
    optimizer = create_optimizer_improved(model, cfg['training'])
    scheduler = create_scheduler_improved(optimizer, cfg['training'])
    
    # 创建训练器
    trainer = DetectionTrainer(
        model=model, 
        optimizer=optimizer, 
        device=device, 
        save_dir=str(exp_dir / 'checkpoints'), 
        log_interval=cfg['training'].get('log_interval', 100), 
        scheduler=scheduler,
        config=cfg
    )

    # 5. 检查点恢复（如果指定）
    start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info(f"🔄 从检查点恢复: {args.resume}")
            trainer.load_checkpoint(args.resume)
            start_epoch = trainer.current_epoch + 1
        else:
            logger.warning(f"⚠️ 检查点不存在: {args.resume}")

    # 6. 训练循环
    logger.info("🎯 开始训练...")
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, cfg['training']['epochs']):
        logger.info(f"⏳ Epoch {epoch+1}/{cfg['training']['epochs']}")
        
        # 训练
        train_stats = trainer.train_epoch(train_loader, epoch)
        
        # 验证
        val_stats = trainer.validate_epoch(val_loader, epoch)
        
        # 检查是否是最佳模型
        current_val_loss = val_stats['val_total_loss']
        is_best = current_val_loss < best_val_loss
        if is_best:
            best_val_loss = current_val_loss
            logger.info(f"🏆 新的最佳模型! 验证损失: {best_val_loss:.4f}")
        
        # 保存检查点
        trainer.save_checkpoint(epoch, train_stats, val_stats)
        
        # 定期生成训练曲线（每5个epoch或最后一个epoch）
        if (epoch + 1) % 5 == 0 or (epoch + 1) == cfg['training']['epochs']:
            vis_dir = exp_dir / 'visualizations'
            vis_dir.mkdir(parents=True, exist_ok=True)
            curve_path = vis_dir / f'training_curves_epoch_{epoch+1}.png'
            success = trainer.plot_training_curves(save_path=str(curve_path))
            if success:
                logger.info(f"📈 训练曲线已保存: {curve_path}")
        
        # 学习率调度
        if scheduler:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(current_val_loss)
            else:
                scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            logger.info(f"📈 当前学习率: {current_lr:.6f}")

    # 7. 训练完成
    logger.info("✅ 训练完成!")
    
    # 生成最终训练曲线
    vis_dir = exp_dir / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)
    final_curve_path = vis_dir / 'training_curves_final.png'
    trainer.plot_training_curves(save_path=str(final_curve_path))
    
    # 打印训练摘要
    trainer.print_training_summary()
    
    # 保存训练历史
    history_path = exp_dir / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(trainer.history, f, indent=4, default=lambda x: float(x) if isinstance(x, (np.float32, np.float64)) else x)
    logger.info(f"📊 训练历史已保存: {history_path}")

    # 8. 最终评估
    logger.info("📊 开始最终评估...")
    
    # 加载最佳模型
    best_checkpoint_path = exp_dir / 'checkpoints' / 'det_checkpoint_best.pth'
    if best_checkpoint_path.exists():
        trainer.load_checkpoint(str(best_checkpoint_path))
        logger.info(f"✅ 加载最佳模型: {best_checkpoint_path}")
    else:
        logger.warning("⚠️ 未找到最佳模型检查点，使用最终模型进行评估")
    
    # 使用评估适配器
    eval_model = EvalAdapter(model)
    
    # 动态获取类别名
    classes = train_dataset.classes
    evaluator = DetectionEvaluator({'num_visualize': 10}, classes)
    
    # 评估
    results = evaluator.evaluate(eval_model, val_loader, vis_dir)
    
    # 生成报告
    generate_comprehensive_report({'detection': results}, vis_dir)
    
    # 保存最终报告
    final_report_path = exp_dir / 'final_report.json'
    with open(final_report_path, 'w') as f:
        json.dump({'detection': results}, f, indent=4, 
                 default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    
    logger.info(f"📄 最终报告已保存: {final_report_path}")
    logger.info("🎉 所有流程完成!")

if __name__ == "__main__":
    main()