from torch.utils.data import DataLoader
from dataloader.TrashCan_dataloader import MultiTaskDataset, multitask_collate
import json
import yaml
from pathlib import Path

def load_TrashCan_dataset(training_config=None):
    """
    实现加载 TrashCan 数据集的逻辑
    保持与原有 train_multitask.py 相同的数据加载逻辑
    """
    
    # 加载已有数据配置
    data_info = load_existing_data_config()

    # 数据集实例化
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
    
    return dl_train, dl_val,ds_train, ds_val




def load_existing_data_config():
        # 加载数据配置逻辑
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