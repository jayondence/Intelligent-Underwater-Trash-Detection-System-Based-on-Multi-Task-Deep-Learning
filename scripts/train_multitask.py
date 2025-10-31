"""极简多任务训练脚本：无依赖，自动生成伪数据，极简模型和损失，1-2个epoch演示。"""

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from data.multitask_dataset import MultiTaskDataset, multitask_collate
from engines.trainer import Trainer
from losses.multitask_loss import MultiTaskLoss
from models.multitask_model import MultiTaskModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train.yaml', help='训练配置文件路径')
    args = parser.parse_args()

    # 读取训练配置
    cfg = yaml.safe_load(Path(args.config).read_text())
    epochs = cfg.get('training', {}).get('epochs', 2)
    batch_size = cfg.get('training', {}).get('batch_size', 2)
    input_size = tuple(cfg.get('training', {}).get('input_size', [64, 64]))
    lr = cfg.get('training', {}).get('optimizer', {}).get('lr', 1e-3)
    lr = float(lr)  # 将字符串转换为浮点数
    save_ckpt = cfg.get('logging', {}).get('save_checkpoint', True)
    save_ckpt_every = cfg.get('logging', {}).get('save_checkpoint_every', 10)
    ckpt_dir = cfg.get('logging', {}).get('checkpoint_dir', 'checkpoints')
    save_loss_curves_epochs = cfg.get('logging', {}).get('save_loss_curves_epochs', 1)
    log_interval = cfg.get('logging', {}).get('log_interval', 100)
    

    # 读取数据集配置
    cfg_path = 'configs/data.yaml'
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    dcfg = cfg.get('dataset', {})
    train_json, val_json = dcfg['train_path'], dcfg['val_path']
    train_root = dcfg.get('train_images_root') or dcfg.get('images_root', '')
    val_root = dcfg.get('val_images_root') or dcfg.get('images_root', '')
    input_size = tuple(dcfg.get('input_size', [640, 640]))
    num_workers = int(dcfg.get('num_workers', 4))
    
    # 读取模型配置（如果需要）
    model_cfg = yaml.safe_load(Path('configs/model.yaml').read_text())

    # 导入正常数据集需要annotation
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
                bbox = ann['bbox']  # [x, y, w, h] in pixels
                cat_name = id_to_name.get(ann['category_id'], 'other')
                img_items[img_id]['annotations'].append({
                    'bbox': bbox, 'category': cat_name, 'format': 'coco'
                })
            return list(img_items.values()), classes

    # 解析 COCO -> annotations
    train_annotations, classes_from_json = build_annotations_from_coco(train_json)
    val_annotations, _ = build_annotations_from_coco(val_json)

    # classes: 以 YAML 为准；若 YAML 无 classes，则用 JSON 的 categories
    classes = cfg.get('classes') or classes_from_json or ['other']

    # aug：当前数据集只支持一个布尔开关
    aug_cfg = cfg.get('augmentation', {})
    aug_enabled = bool(aug_cfg.get('enabled', False))

    # enhancement 模式（若你的配置有的话）
    enh_mode = cfg.get('enhancement', {}).get('mode', 'hist_eq')

    # 构建数据集 - 支持真实数据和伪数据回退
    def create_dataset(annotations, img_root, input_size, classes, aug, enh_mode, fallback_samples=32):
        if annotations and Path(img_root).exists():
            # 使用真实数据
            print("使用真实数据集进行训练/验证")
            return MultiTaskDataset(
                annotations=annotations, img_root=img_root, input_size=input_size,
                classes=classes, aug=aug, enh_mode=enh_mode
            )
        else:
            # 回退到伪数据
            print(f"真实数据不可用，生成{fallback_samples}个伪样本")
            return MultiTaskDataset(
                annotations=[], img_root='', input_size=input_size,
                classes=classes or ['plastic', 'metal', 'other'], aug=True, num_samples=fallback_samples
            )

    ds_train = create_dataset(train_annotations, train_root, input_size, classes, aug_enabled, enh_mode)
    ds_val = create_dataset(val_annotations, val_root, input_size, classes, False, enh_mode, fallback_samples=8)

    # 训练参数
    train_cfg = cfg.get('training', {})
    batch_size = int(train_cfg.get('batch_size', 2))
    
    # DataLoader
    dl_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, collate_fn=multitask_collate)
    dl_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=multitask_collate)
    
    # 模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MultiTaskModel(cfg=model_cfg)
    model.to(device)

    # optimizer 和 criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = MultiTaskLoss(cfg=model_cfg)

    # 训练器
    trainer = Trainer(model, optimizer, criterion, device, save_dir='pics/visualization')

    # 训练循环
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(exist_ok=True)
    best_loss = float('inf')
    for epoch in range(1, epochs + 1):
        # 训练和验证
        train_stats = trainer.train_epoch(dl_train, epoch, log_interval=log_interval)
        val_stats = trainer.validate_epoch(dl_val, epoch)
        print(f"Epoch {epoch} finished. Train stats: {train_stats} | Val stats: {val_stats}")
        
        # 使用验证集loss作为最佳模型判断标准
        val_loss = val_stats.get('val_total_loss', float('inf'))

        # 保存最新权重
        if save_ckpt:
            latest_path = ckpt_dir / "latest.pth"
            torch.save({
                'epoch': epoch, 
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_stats': train_stats,
                'val_stats': val_stats
            }, latest_path)
        
        # 保存按间隔的权重
        if save_ckpt and (epoch % save_ckpt_every == 0 or epoch == epochs):
            ckpt_path = ckpt_dir / f"epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch, 
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_stats': train_stats,
                'val_stats': val_stats
            }, ckpt_path)
            print(f"模型已保存到: {ckpt_path}")
        
        # 保存最佳权重（按最低验证loss）
        if save_ckpt and val_loss < best_loss:
            best_loss = val_loss
            best_path = ckpt_dir / "best.pth"
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_stats': train_stats,
                'val_stats': val_stats,
                'best_loss': best_loss
            }, best_path)
            print(f"最佳模型已保存到: {best_path} (val_loss={best_loss:.4f})")

        # 指定epoch后保存曲线
        if epoch % save_loss_curves_epochs == 0:  
            trainer.plot_training_curves()


    print("训练流程已跑通！")


if __name__ == '__main__':
    main()
