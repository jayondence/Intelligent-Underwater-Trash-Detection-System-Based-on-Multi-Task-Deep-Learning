# data/multitask_dataset.py
"""多任务水下垃圾检测数据集 - 稳定版本"""

from typing import List, Optional, Tuple
import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

def _resize_image(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """调整图像尺寸"""
    return cv2.resize(img, (size[1], size[0]))

def _normalize(img: np.ndarray) -> np.ndarray:
    """归一化图像到[0,1]并转换为channel-first格式"""
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return img

def generate_enhancement_hist_eq(img: np.ndarray) -> np.ndarray:
    """应用直方图均衡化增强"""
    img_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(img_ycrcb)
    y_eq = cv2.equalizeHist(y)
    img_eq = cv2.merge((y_eq, cr, cb))
    img_bgr = cv2.cvtColor(img_eq, cv2.COLOR_YCrCb2BGR)
    return img_bgr

def generate_enhancement_color_correction(img: np.ndarray) -> np.ndarray:
    """应用颜色校正增强"""
    img_float = img.astype(np.float32)
    avg_b = np.mean(img_float[:, :, 0])
    avg_g = np.mean(img_float[:, :, 1])
    avg_r = np.mean(img_float[:, :, 2])
    avg = (avg_b + avg_g + avg_r) / 3.0
    kb = avg / (avg_b + 1e-8)
    kg = avg / (avg_g + 1e-8)
    kr = avg / (avg_r + 1e-8)
    img_corr = np.zeros_like(img_float)
    img_corr[:, :, 0] = img_float[:, :, 0] * kb
    img_corr[:, :, 1] = img_float[:, :, 1] * kg
    img_corr[:, :, 2] = img_float[:, :, 2] * kr
    img_corr = np.clip(img_corr, 0, 255).astype(np.uint8)
    return img_corr

class MultiTaskDataset(Dataset):
    """多任务水下垃圾检测数据集"""
    
    def __init__(self, annotations: List[dict], img_root: str = '',
                 input_size: Tuple[int, int] = (640, 640), classes: Optional[List[str]] = None,
                 aug: bool = True, enh_mode: str = 'hist_eq'):
        super().__init__()
        self.input_size = input_size
        self.classes = classes or ['plastic', 'metal', 'other']
        self.aug = aug
        self.enh_mode = enh_mode
        self.img_root = img_root
        self.annotations = annotations
        
        # 验证数据
        self._validate_annotations()

    def _validate_annotations(self):
        """验证注解数据格式"""
        if not self.annotations:
            raise ValueError("注解列表不能为空")
        
        valid_annotations = []
        for ann in self.annotations:
            if 'image_path' in ann or 'file_name' in ann:
                valid_annotations.append(ann)
        
        if not valid_annotations:
            raise ValueError("未找到有效的图像路径注解")
            
        self.annotations = valid_annotations

    def __len__(self) -> int:
        return len(self.annotations)

    def _load_image(self, img_path: str) -> np.ndarray:
        """加载图像"""
        if not img_path:
            raise ValueError("图像路径不能为空")
            
        full_path = img_path if os.path.isabs(img_path) else os.path.join(self.img_root, img_path)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"图像文件不存在: {full_path}")
            
        img = cv2.imread(full_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法加载图像: {full_path}")
            
        return img

    def _parse_detection_targets(self, ann: dict, orig_shape: Tuple[int, int]) -> dict:
        """解析检测注解为目标格式"""
        H, W = orig_shape
        boxes = []
        labels = []
        
        for a in ann.get('annotations', []):
            if a.get('format') == 'yolo':
                # YOLO格式: [x_center, y_center, width, height] 归一化坐标
                x_c, y_c, w, h = a['bbox']
                x1 = x_c - w / 2
                y1 = y_c - h / 2
                x2 = x_c + w / 2
                y2 = y_c + h / 2
            else:
                # COCO格式: [x, y, width, height] 绝对坐标
                x, y, w_box, h_box = a['bbox']
                x1 = x / W
                y1 = y / H
                x2 = (x + w_box) / W
                y2 = (y + h_box) / H
            
            cls_name = a.get('category', 'other')
            try:
                label = self.classes.index(cls_name)
            except ValueError:
                label = len(self.classes) - 1  # 默认为最后一个类别
                
            boxes.append([x1, y1, x2, y2])
            labels.append(label)

        if len(boxes) == 0:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)
        else:
            boxes = np.array(boxes, dtype=np.float32)
            labels = np.array(labels, dtype=np.int64)

        return {'boxes': boxes, 'labels': labels}

    def __getitem__(self, idx: int):
        """获取数据项 - 🎯 关键：始终提供增强目标作为监督信号"""
        item = self.annotations[idx]
        img_path = item.get('image_path') or item.get('file_name')
        
        if not img_path:
            raise ValueError(f"注解项 {idx} 中缺少图像路径")
        
        # 加载图像
        img = self._load_image(img_path)
        orig_h, orig_w = img.shape[:2]

        # 数据增强
        if self.aug:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)  # 水平翻转
            if random.random() < 0.1:
                angle = random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D((orig_w/2, orig_h/2), angle, 1.0)
                img = cv2.warpAffine(img, M, (orig_w, orig_h), flags=cv2.INTER_LINEAR)

        # 调整尺寸
        img_resized = _resize_image(img, self.input_size)

        # 🎯 关键修改：始终生成传统算法增强目标
        # 这为增强器提供了明确的监督信号，避免训练不稳定
        if self.enh_mode == 'hist_eq':
            enh_target = generate_enhancement_hist_eq(img_resized)
        else:
            enh_target = generate_enhancement_color_correction(img_resized)

        # 解析检测目标
        det_target = self._parse_detection_targets(item, (orig_h, orig_w))

        # 转换为Tensor
        img_tensor = torch.from_numpy(_normalize(img_resized))
        enh_tensor = torch.from_numpy(_normalize(enh_target))
        boxes = torch.from_numpy(det_target['boxes']).float()
        labels = torch.from_numpy(det_target['labels']).long()

        detection = {'boxes': boxes, 'labels': labels}

        return img_tensor, detection, enh_tensor

def multitask_collate(batch):
    """批次数据整理函数 - 接口保持不变"""
    imgs = [b[0] for b in batch]
    dets = [b[1] for b in batch]
    enhs = [b[2] for b in batch]

    imgs = torch.stack(imgs, dim=0)
    enhs = torch.stack(enhs, dim=0)

    return imgs, dets, enhs