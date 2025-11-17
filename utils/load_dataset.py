'''该脚本用于保存与原有 train_multitask.py 相同的数据加载逻辑，以确保兼容性。'''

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