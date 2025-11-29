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
from dataloader.standalone_detector_dataloader import create_detection_dataloader
from engines.standalone_detector_trainer import DetectionTrainer
from utils.evaluation import DetectionEvaluator, generate_comprehensive_report
from utils.config_loader import ConfigManager
from utils.logger import setup_logging, get_logger
from utils.checkpoint import CheckpointManager
from utils.training import create_optimizer_improved, create_scheduler_improved

# ==========================================
# 🟢 核心修改：升级版适配器
# ==========================================
class EvalAdapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        
        # 评估器只认 'detector_head'，我们手动把你的 'detection_head' 指给它
        # 这样评估器就会知道："哦！这是 Faster R-CNN！"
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
    parser = argparse.ArgumentParser(description="检测基线训练 (修复评估版)")
    parser.add_argument('--config', type=str, default='configs/detection_baseline.yaml')
    args = parser.parse_args()

    # 1. 配置与日志
    config_manager = ConfigManager()
    cfg = config_manager.load_and_merge_configs(experiment_config_path=args.config)
    if 'optimizer' not in cfg['training']:
        cfg['training']['optimizer'] = {'type': 'SGD', 'lr': cfg['training']['lr'], 'momentum': 0.9, 'weight_decay': 0.0005}
    if 'version' not in cfg['experiment']: cfg['experiment']['version'] = 'baseline_v1'

    exp_dir = config_manager.setup_experiment_directory()
    logger = setup_logging(exp_dir=exp_dir)
    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else "cpu")
    
    logger.info(f"实验启动: {exp_dir}")

    # 2. 数据准备
    from pycocotools.coco import COCO
    def load_coco_anns(json_path):
        if not os.path.exists(json_path): raise FileNotFoundError(f"找不到: {json_path}")
        coco = COCO(json_path)
        img_ids = coco.getImgIds()
        return [{'image_path': coco.loadImgs(id)[0]['file_name'], 
                 'annotations': [{'bbox': ann['bbox'], 'category': coco.loadCats(ann['category_id'])[0]['name'], 'format': 'coco'} 
                 for ann in coco.loadAnns(coco.getAnnIds(imgIds=id))]} for id in img_ids]

    data_cfg = cfg['data']
    train_anns = load_coco_anns(data_cfg['train_json'])
    val_anns = load_coco_anns(data_cfg['val_json'])

    train_loader = create_detection_dataloader(train_anns, data_cfg['train_img_root'], 
                                             cfg['training']['batch_size'], cfg['data'].get('num_workers', 0), True)
    val_loader = create_detection_dataloader(val_anns, data_cfg['val_img_root'], 
                                           cfg['training']['batch_size'], cfg['data'].get('num_workers', 0), False)

    # 3. 初始化
    model = create_multitask_detector(cfg['model']['num_classes']).to(device)
    optimizer = create_optimizer_improved(model, cfg['training'])
    scheduler = create_scheduler_improved(optimizer, cfg['training'])
    ckpt_manager = CheckpointManager(exp_dir / 'checkpoints', checkpoint_interval=10)
    
    trainer = DetectionTrainer(model, optimizer, device=device, save_dir=str(exp_dir / 'checkpoints'), 
                             log_interval=cfg['training'].get('log_interval', 20), scheduler=scheduler)

    # 4. 训练
    logger.info(" 开始训练...")
    best_loss = float('inf')
    
    for epoch in range(cfg['training']['epochs']):
        train_stats = trainer.train_epoch(train_loader, epoch)
        val_stats = trainer.validate_epoch(val_loader, epoch)
        
        is_best = val_stats['val_total_loss'] < best_loss
        if is_best: best_loss = val_stats['val_total_loss']
        
        ckpt_manager.save_checkpoint(model, optimizer, epoch, train_stats, val_stats, is_best, scheduler)
        if scheduler: scheduler.step()

    trainer.plot_training_curves(save_path=str(exp_dir / 'visualizations' / 'loss_curves.png'))

    # 5. 评估
    logger.info("开始评估...")
    best_ckpt = ckpt_manager.get_best_checkpoint()
    if best_ckpt: ckpt_manager.load_checkpoint(best_ckpt, model)
    
    # 使用修改后的适配器
    eval_model = EvalAdapter(model)
    vis_dir = exp_dir / 'visualizations'
    
    # 动态获取类别名
    classes = cfg['data'].get('classes', [f'class_{i}' for i in range(cfg['model']['num_classes'])])
    evaluator = DetectionEvaluator({'num_visualize': 5}, classes)
    
    results = evaluator.evaluate(eval_model, val_loader, vis_dir)
    
    generate_comprehensive_report({'detection': results}, vis_dir)
    with open(exp_dir / 'final_report.json', 'w') as f:
        json.dump({'detection': results}, f, indent=4, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)
    
    logger.info(" 完成！")

if __name__ == "__main__":
    main()