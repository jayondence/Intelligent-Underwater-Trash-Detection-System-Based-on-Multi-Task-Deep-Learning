import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from pycocotools.coco import COCO
from PIL import Image
import os
import random
import numpy as np
from config import Config


class TrashCanDataset(Dataset):
    """TrashCan数据集加载器"""
    
    def __init__(self, annotation_file, img_dir, transforms=None, training=True):
        """
        初始化数据集
        
        Args:
            annotation_file: COCO格式标注文件路径
            img_dir: 图片目录
            transforms: 数据增强
            training: 是否为训练模式
        """
        self.coco = COCO(annotation_file)
        self.img_dir = img_dir
        self.transforms = transforms
        self.training = training
        
        # 获取所有图片ID
        self.image_ids = list(self.coco.imgs.keys())
        
        # 加载类别信息
        self.categories = self.coco.loadCats(self.coco.getCatIds())
        self.category_ids = [cat['id'] for cat in self.categories]
        
        # 创建类别ID到连续ID的映射（从1开始）
        self.cat_id_to_continuous = {cat_id: i+1 for i, cat_id in enumerate(self.category_ids)}
        
        print(f"数据集加载完成: {len(self.image_ids)} 张图片, {len(self.categories)} 个类别")
        
        # 检查空标注图片
        empty_images = []
        for img_id in self.image_ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            if len(ann_ids) == 0:
                empty_images.append(img_id)
        
        if empty_images:
            print(f"警告: 发现 {len(empty_images)} 张图片没有标注框")
            if training:
                print("训练模式下将过滤空标注图片...")
                self.image_ids = [img_id for img_id in self.image_ids if img_id not in empty_images]
                print(f"过滤后剩余 {len(self.image_ids)} 张图片")
        
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        # 获取图片ID
        img_id = self.image_ids[idx]
        
        # 获取图片信息
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        
        # 加载图片
        image = Image.open(img_path).convert("RGB")
        
        # 获取该图片的所有标注
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        annotations = self.coco.loadAnns(ann_ids)
        
        # 提取边界框和类别标签
        boxes = []
        labels = []
        
        for ann in annotations:
            # 跳过没有bbox的标注（有些可能有segmentation但没有bbox）
            if 'bbox' not in ann or len(ann['bbox']) != 4:
                continue
                
            # COCO标注格式: [x, y, width, height] -> 转换为 [x1, y1, x2, y2]
            x, y, w, h = ann['bbox']
            if w <= 0 or h <= 0:  # 跳过无效的bbox
                continue
                
            boxes.append([x, y, x + w, y + h])
            
            # 映射到连续ID
            original_cat_id = ann['category_id']
            if original_cat_id in self.cat_id_to_continuous:
                labels.append(self.cat_id_to_continuous[original_cat_id])
            else:
                # 如果类别ID不在映射中，跳过这个标注
                continue
        
        # 转换为Tensor - 处理空标注的情况
        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            # 创建空的tensor，但需要正确的维度
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        
        # 创建目标字典
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([img_id]),
        }
        
        # 只在有标注的情况下添加这些字段
        if len(boxes) > 0:
            target['area'] = torch.as_tensor([ann['area'] for ann in annotations], dtype=torch.float32)
            target['iscrowd'] = torch.as_tensor([ann.get('iscrowd', 0) for ann in annotations], dtype=torch.int64)
        else:
            target['area'] = torch.zeros((0,), dtype=torch.float32)
            target['iscrowd'] = torch.zeros((0,), dtype=torch.int64)
        
        # 应用数据增强
        if self.transforms:
            image, target = self.transforms(image, target)
        
        return image, target


class Compose:
    """组合多个变换"""
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class ToTensor:
    """将PIL图像转换为Tensor"""
    def __call__(self, image, target):
        image = TF.to_tensor(image)
        return image, target


class RandomHorizontalFlip:
    """随机水平翻转"""
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, image, target):
        if random.random() < self.prob and len(target['boxes']) > 0:
            # 获取图片尺寸
            width = image.shape[2]  # 注意：image已经是Tensor，shape为[C, H, W]
            
            # 翻转图像
            image = TF.hflip(image)
            
            # 翻转边界框坐标
            boxes = target['boxes']
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
            target['boxes'] = boxes
        
        return image, target


def get_transform(train=True):
    """获取数据增强变换"""
    transforms = []
    
    # 转换为Tensor
    transforms.append(ToTensor())
    
    if train:
        # 训练时的数据增强
        transforms.append(RandomHorizontalFlip(0.5))
    
    return Compose(transforms)


def collate_fn(batch):
    """自定义批处理函数"""
    return tuple(zip(*batch))


def get_data_loaders(debug_mode=False):
    """获取数据加载器"""
    
    if debug_mode:
        print("⚠️ 进入调试模式：使用微型数据集")
        
        # 创建微型数据集
        train_dataset = MiniTrashCanDataset(
            annotation_file=Config.TRAIN_JSON,
            img_dir=Config.TRAIN_IMG_DIR,
            transforms=get_transform(train=True),
            training=True,
            max_samples=100,  # 100张训练图片
            max_annotations_per_image=2
        )
        
        val_dataset = MiniTrashCanDataset(
            annotation_file=Config.VAL_JSON,
            img_dir=Config.VAL_IMG_DIR,
            transforms=get_transform(train=False),
            training=False,
            max_samples=10,  # 10张验证图片
            max_annotations_per_image=2
        )
    else:
        # 正常数据集
        train_dataset = TrashCanDataset(
            annotation_file=Config.TRAIN_JSON,
            img_dir=Config.TRAIN_IMG_DIR,
            transforms=get_transform(train=True),
            training=True
        )
        
        val_dataset = TrashCanDataset(
            annotation_file=Config.VAL_JSON,
            img_dir=Config.VAL_IMG_DIR,
            transforms=get_transform(train=False),
            training=False
        )
    
    # 数据加载器（调试时用更小的batch_size）
    batch_size = 1 if debug_mode else Config.BATCH_SIZE
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=not debug_mode,  # 调试时不shuffle，便于复现
        num_workers=0 if debug_mode else Config.NUM_WORKERS,  # 调试时单进程
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if debug_mode else Config.NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader

class MiniTrashCanDataset(TrashCanDataset):
    """微型数据集用于调试"""
    
    def __init__(self, annotation_file, img_dir, transforms=None, training=True, 
                 max_samples=20, max_annotations_per_image=3):
        super().__init__(annotation_file, img_dir, transforms, training)
        
        # 截取少量样本
        self.image_ids = self.image_ids[:max_samples]
        self._max_annotations = max_annotations_per_image
        
        print(f"创建微型数据集: {len(self.image_ids)} 张图片")
    
    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)
        
        # 限制每张图片的标注数量
        if len(target['boxes']) > self._max_annotations:
            indices = torch.randperm(len(target['boxes']))[:self._max_annotations]
            target['boxes'] = target['boxes'][indices]
            target['labels'] = target['labels'][indices]
            if 'area' in target:
                target['area'] = target['area'][indices]
            if 'iscrowd' in target:
                target['iscrowd'] = target['iscrowd'][indices]
        
        return image, target