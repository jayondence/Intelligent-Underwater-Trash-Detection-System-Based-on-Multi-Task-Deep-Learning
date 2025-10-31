"""Dataset that returns (image, detection_target, enhancement_target).

Supports simple COCO or YOLO-style annotations (placeholders) and generates
enhancement targets using OpenCV histogram equalization or a simple color
correction method.
"""

from typing import List, Optional, Tuple

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _resize_image(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (size[1], size[0]))


def _normalize(img: np.ndarray) -> np.ndarray:
    # normalize to [0,1] and channel-first
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return img


def generate_enhancement_hist_eq(img: np.ndarray) -> np.ndarray:
    """Apply histogram equalization on the Y channel in YCrCb space."""
    img_ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(img_ycrcb)
    y_eq = cv2.equalizeHist(y)
    img_eq = cv2.merge((y_eq, cr, cb))
    img_bgr = cv2.cvtColor(img_eq, cv2.COLOR_YCrCb2BGR)
    return img_bgr


def generate_enhancement_color_correction(img: np.ndarray) -> np.ndarray:
    """Simple color correction: gray world assumption scaling per channel."""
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
    """Dataset for multi-task underwater debris: detection + enhancement.

    支持自动生成伪数据（无真实注释时），保证流程可跑通。
    Args:
        annotations: list of dicts with keys {image_path, annotations} or path to annotation file
        img_root: root folder for images
        input_size: (H, W)
        classes: list of class names
        aug: whether to apply random flip/rotate
        enh_mode: 'hist_eq' or 'color_corr' to choose enhancement generation
        num_samples: 若无注释时自动生成的样本数
    """

    def __init__(self, annotations: Optional[List[dict]] = None, img_root: str = '',
                 input_size: Tuple[int, int] = (640, 640), classes: Optional[List[str]] = None,
                 aug: bool = True, enh_mode: str = 'hist_eq', num_samples: int = 32):
        super().__init__()
        self.input_size = input_size
        self.classes = classes or ['plastic', 'metal', 'other']
        self.aug = aug
        self.enh_mode = enh_mode
        self.img_root = img_root
        # 自动生成伪数据
        if annotations is None or len(annotations) == 0:
            self.annotations = self._generate_fake_annotations(num_samples)
        else:
            self.annotations = annotations

    def _generate_fake_annotations(self, num_samples: int) -> List[dict]:
        fake_anns = []
        H, W = self.input_size
        for i in range(num_samples):
            # 随机生成1-3个目标
            n_obj = random.randint(1, 3)
            boxes = []
            for _ in range(n_obj):
                x1 = random.uniform(0.1, 0.7)
                y1 = random.uniform(0.1, 0.7)
                w = random.uniform(0.1, 0.3)
                h = random.uniform(0.1, 0.3)
                x2 = min(x1 + w, 0.95)
                y2 = min(y1 + h, 0.95)
                cls = random.choice(self.classes)
                # 伪数据直接用yolo格式
                bbox = [ (x1 + x2)/2, (y1 + y2)/2, x2-x1, y2-y1 ]
                boxes.append({'bbox': bbox, 'category': cls, 'format': 'yolo'})
            fake_anns.append({
                'image_path': None,  # 无真实图片
                'annotations': boxes
            })
        return fake_anns


    def __len__(self) -> int:
        return len(self.annotations)

    def _load_image(self, img_path: str) -> np.ndarray:
        # 若无真实图片，生成随机噪声图像
        if img_path is None:
            img = np.random.randint(0, 256, (self.input_size[0], self.input_size[1], 3), dtype=np.uint8)
        else:
            p = img_path if os.path.isabs(img_path) else os.path.join(self.img_root, img_path)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                img = np.random.randint(0, 256, (self.input_size[0], self.input_size[1], 3), dtype=np.uint8)
        return img

    def _parse_detection_targets(self, ann: dict, orig_shape: Tuple[int, int]) -> dict:
        """Parse detection annotations into a tensor of boxes/labels in normalized coords.

        Supports both YOLO (x_center,y_center,w,h) normalized or COCO style boxes.
        The provided annotation dict is expected to have either 'yolo' or 'coco' key.
        """
        H, W = orig_shape
        boxes = []
        labels = []
        anns = ann.get('annotations', [])
        for a in anns:
            if a.get('format') == 'yolo':
                # values already normalized
                x_c, y_c, w, h = a['bbox']
                x1 = x_c - w / 2
                y1 = y_c - h / 2
                x2 = x_c + w / 2
                y2 = y_c + h / 2
            else:
                # assume COCO [x,y,w,h] in absolute pixels
                x, y, w_box, h_box = a['bbox']
                x1 = x / W
                y1 = y / H
                x2 = (x + w_box) / W
                y2 = (y + h_box) / H
            cls_name = a.get('category', 'other')
            try:
                label = self.classes.index(cls_name)
            except ValueError:
                label = len(self.classes) - 1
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
        item = self.annotations[idx]
        img_path = item.get('image_path') or item.get('file_name')
        img = self._load_image(img_path)
        orig_h, orig_w = img.shape[:2]

        # augmentation: random flip and rotation
        if self.aug:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)  # horizontal
            if random.random() < 0.1:
                angle = random.uniform(-15, 15)
                M = cv2.getRotationMatrix2D((orig_w/2, orig_h/2), angle, 1.0)
                img = cv2.warpAffine(img, M, (orig_w, orig_h), flags=cv2.INTER_LINEAR)

        # resize
        img_resized = _resize_image(img, self.input_size)

        # generate enhancement target
        if self.enh_mode == 'hist_eq':
            enh_target = generate_enhancement_hist_eq(img_resized)
        else:
            enh_target = generate_enhancement_color_correction(img_resized)

        # detection targets parsing (use orig bounding boxes coordinates relative to original size)
        det_target = self._parse_detection_targets(item, (orig_h, orig_w))

        # normalize images to tensor
        img_tensor = torch.from_numpy(_normalize(img_resized))
        enh_tensor = torch.from_numpy(_normalize(enh_target))

        # convert boxes and labels to tensors
        boxes = torch.from_numpy(det_target['boxes']).float()
        labels = torch.from_numpy(det_target['labels']).long()

        detection = {'boxes': boxes, 'labels': labels}

        return img_tensor, detection, enh_tensor


def multitask_collate(batch):
    """Collate function for MultiTaskDataset.

    batch: list of tuples (img_tensor, detection_dict, enh_tensor)
    Returns: imgs (B,C,H,W), list of detection dicts, enh_tensors stacked (B,C,H,W)
    """
    imgs = [b[0] for b in batch]
    dets = [b[1] for b in batch]
    enhs = [b[2] for b in batch]

    imgs = torch.stack(imgs, dim=0)
    enhs = torch.stack(enhs, dim=0)

    return imgs, dets, enhs
