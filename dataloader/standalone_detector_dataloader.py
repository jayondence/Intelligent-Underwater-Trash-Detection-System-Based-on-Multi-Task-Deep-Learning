import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional

def _resize_image(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (size[1], size[0]))

def _normalize(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return img

class DetectionDataset(Dataset):
    def __init__(self, annotations: List[dict], img_root: str = '',
                 input_size: Tuple[int, int] = (640, 640), classes: Optional[List[str]] = None,
                 aug: bool = True):
        self.input_size = input_size
        self.classes = classes or ['plastic', 'metal', 'other'] 
        self.aug = aug
        self.img_root = img_root
        self.annotations = [ann for ann in annotations if 'image_path' in ann]

    def __len__(self) -> int:
        return len(self.annotations)

    def _load_image(self, img_path: str) -> np.ndarray:
        full_path = img_path if os.path.isabs(img_path) else os.path.join(self.img_root, img_path)
        if not os.path.exists(full_path): raise FileNotFoundError(f"找不到图片: {full_path}")
        return cv2.cvtColor(cv2.imread(full_path), cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        item = self.annotations[idx]
        img = self._load_image(item['image_path'])
        h, w = img.shape[:2]
        
        img = _resize_image(img, self.input_size)
        scale_x, scale_y = self.input_size[1] / w, self.input_size[0] / h
        
        boxes, labels = [], []
        for ann in item['annotations']:
            if ann['format'] == 'coco':
                x, y, wb, hb = ann['bbox']
                x1, y1, x2, y2 = x*scale_x, y*scale_y, (x+wb)*scale_x, (y+hb)*scale_y
                
                try: label = self.classes.index(ann['category']) + 1
                except: label = len(self.classes)
                
                if x2>x1 and y2>y1:
                    boxes.append([x1, y1, x2, y2])
                    labels.append(label)
        
        target = {}
        target['boxes'] = torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0,4), dtype=torch.float32)
        target['labels'] = torch.tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)
        
        return torch.from_numpy(_normalize(img)), target

# 以前返回的是 tuple(zip(*batch)) -> (img_tuple, target_tuple)
# 现在修改为堆叠图片，返回 (img_tensor, target_list)
def detection_collate(batch):
    imgs = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    
    # 将图片列表堆叠成一个大 Tensor [Batch, 3, H, W]
    # 这样 utils/evaluation.py 里的 img.to(device) 就不会报错了
    imgs_tensor = torch.stack(imgs, dim=0)
    
    return imgs_tensor, targets

def create_detection_dataloader(annotations, img_root, batch_size=4, num_workers=4, shuffle=True):
    dataset = DetectionDataset(annotations, img_root)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                      num_workers=num_workers, collate_fn=detection_collate)