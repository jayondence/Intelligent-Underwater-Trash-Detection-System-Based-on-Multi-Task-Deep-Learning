# data/multitask_dataset.py
"""多任务水下垃圾检测数据集 - 修正版本"""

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

    def _apply_safe_augmentation(self, img: np.ndarray) -> np.ndarray:
        """
        应用安全的数据增强 - 仅使用不影响几何结构的增强方法
        确保检测和增强任务看到相同的图像内容
        """
        if not self.aug:
            return img
            
        augmented = img.copy()
        
        # 仅使用不影响边界框的增强方法
        # 1. 亮度调整
        if random.random() < 0.3:
            alpha = random.uniform(0.7, 1.3)  # 亮度因子
            beta = random.randint(-20, 20)    # 对比度偏移
            augmented = cv2.convertScaleAbs(augmented, alpha=alpha, beta=beta)
        
        # 2. 高斯噪声
        if random.random() < 0.2:
            noise = np.random.normal(0, random.uniform(5, 15), augmented.shape)
            augmented = cv2.add(augmented, noise.astype(np.uint8))
        
        # 3. 高斯模糊
        if random.random() < 0.2:
            kernel_size = random.choice([3, 5])
            augmented = cv2.GaussianBlur(augmented, (kernel_size, kernel_size), 0)
        
        return augmented

    def __getitem__(self, idx: int):
        """获取数据项 - 修正版本：保持检测与增强任务的几何一致性"""
        item = self.annotations[idx]
        img_path = item.get('image_path') or item.get('file_name')
        
        if not img_path:
            raise ValueError(f"注解项 {idx} 中缺少图像路径")
        
        # 1. 加载原始图像
        img = self._load_image(img_path)
        orig_h, orig_w = img.shape[:2]

        # 2. 应用安全的数据增强（同时影响检测和增强任务）
        img = self._apply_safe_augmentation(img)

        # 3. 调整图像尺寸
        img_resized = _resize_image(img, self.input_size)

        # 4. 基于相同的图像生成增强目标
        # 🎯 关键：增强目标与检测输入基于相同的图像内容
        if self.enh_mode == 'hist_eq':
            enh_target = generate_enhancement_hist_eq(img_resized)
        else:
            enh_target = generate_enhancement_color_correction(img_resized)

        # 5. 解析检测目标（无需几何变换，保持原始坐标）
        det_target = self._parse_detection_targets(item, (orig_h, orig_w))

        # 6. 转换为Tensor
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