import os, json, cv2, torch
from torch.utils.data import Dataset
import numpy as np

class MultiTaskDataset(Dataset):
    def __init__(self, ds_cfg, classes, img_size=640, split='train'):
        self.img_root = ds_cfg['img_root']
        self.enh_ref_root = ds_cfg.get('enh_ref_root', None)
        self.det_annot = ds_cfg.get('det_annot', None)
        self.classes = classes
        self.class_to_id = {c:i for i,c in enumerate(classes)}
        self.img_size = img_size
        self.split = split
        self.records = self._load_records()

    def _load_records(self):
        # 简化：假设det_annot为COCO风格。实际可按TrashCan/SeaClear解析。
        if self.det_annot and os.path.isfile(self.det_annot):
            with open(self.det_annot, 'r') as f:
                coco = json.load(f)
            images = {img['id']: img for img in coco['images']}
            anns_by_img = {}
            for ann in coco['annotations']:
                anns_by_img.setdefault(ann['image_id'], []).append(ann)
            records = []
            for img_id, meta in images.items():
                rec = {
                    'file': os.path.join(self.img_root, meta['file_name']),
                    'anns': anns_by_img.get(img_id, []),
                    'img_id': img_id,
                    'width': meta['width'],
                    'height': meta['height']
                }
                if self.enh_ref_root:
                    ref_path = os.path.join(self.enh_ref_root, meta['file_name'])
                    rec['enh_ref'] = ref_path if os.path.isfile(ref_path) else None
                records.append(rec)
            return records
        else:
            # 无标注/仅增强参考
            files = [os.path.join(self.img_root, f) for f in os.listdir(self.img_root) if f.lower().endswith(('.jpg','.png','.jpeg'))]
            return [{'file': fp, 'anns': [], 'img_id': i, 'width': None, 'height': None, 'enh_ref': None} for i, fp in enumerate(files)]

    def __len__(self): return len(self.records)

    def _resize_pad(self, img, size):
        h, w = img.shape[:2]
        scale = min(size/w, size/h)
        nw, nh = int(w*scale), int(h*scale)
        img_resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((size, size, 3), dtype=img_resized.dtype)
        top = (size - nh)//2; left = (size - nw)//2
        canvas[top:top+nh, left:left+nw] = img_resized
        return canvas, scale, left, top, (h, w)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = cv2.imread(rec['file'])
        assert img is not None, f"Image not found: {rec['file']}"
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized, scale, pad_x, pad_y, (oh, ow) = self._resize_pad(img, self.img_size)

        # 组装检测targets
        boxes, labels = [], []
        for ann in rec['anns']:
            x,y,w,h = ann['bbox']
            # COCO bbox为x,y,w,h（原图尺度），映射到resize+pad坐标
            x2, y2 = x+w, y+h
            x = x*scale + pad_x; y = y*scale + pad_y
            x2 = x2*scale + pad_x; y2 = y2*scale + pad_y
            boxes.append([x,y,x2,y2])
            # 简化：假设类别id已经与classes对齐
            labels.append(ann['category_id'])
        det_targets = {'boxes': torch.tensor(boxes, dtype=torch.float32),
                       'labels': torch.tensor(labels, dtype=torch.long)}

        # 增强参考（可选）
        enh_ref = None
        if rec.get('enh_ref', None):
            er = cv2.imread(rec['enh_ref'])
            if er is not None:
                er = cv2.cvtColor(er, cv2.COLOR_BGR2RGB)
                enh_ref,_,_,_,_ = self._resize_pad(er, self.img_size)

        sample = {
            'image': torch.from_numpy(img_resized).permute(2,0,1).float()/255.0,
            'det_targets': det_targets,
            'has_det': torch.tensor(1 if len(boxes)>0 else 0, dtype=torch.uint8),
            'enh_targets': torch.from_numpy(enh_ref).permute(2,0,1).float()/255.0 if enh_ref is not None else None,
            'has_enh': torch.tensor(1 if enh_ref is not None else 0, dtype=torch.uint8),
            'meta': {'img_path': rec['file'], 'img_id': rec['img_id']}
        }