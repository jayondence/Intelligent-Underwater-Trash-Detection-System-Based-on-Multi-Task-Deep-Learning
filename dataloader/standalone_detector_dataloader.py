# dataloader/standalone_detector_dataloader.py
import torch
from torch.utils.data import DataLoader
from dataloader.TrashCan_dataloader import MultiTaskDataset
from utils.load_dataset import load_existing_data_config

class DetectionOnlyDataset(MultiTaskDataset):
    """
    纯检测数据集 - 继承自多任务数据集，但只返回检测相关的数据
    复用多任务数据集的全部预处理逻辑
    """
    def __getitem__(self, idx: int):
        # 调用父类的getitem获取完整数据
        img_tensor, detection, _ = super().__getitem__(idx)
        
        # 只返回图像和检测目标
        return img_tensor, detection

def detection_collate(batch):
    """纯检测任务的批次整理函数"""
    imgs = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    
    # 将图片列表堆叠成一个大 Tensor [Batch, 3, H, W]
    imgs_tensor = torch.stack(imgs, dim=0)
    
    return imgs_tensor, targets

def create_detection_dataloader(annotations=None, img_root=None, batch_size=4, 
                               num_workers=4, shuffle=True, training_config=None):
    """
    创建纯检测数据加载器 - 复用多任务数据集的配置逻辑
    
    Args:
        annotations: 注解列表（可选，如为None则自动加载）
        img_root: 图像根目录（可选）
        batch_size: 批次大小
        num_workers: 工作进程数
        shuffle: 是否打乱
        training_config: 训练配置（可选）
    """
    
    # 如果没有提供注解，则自动加载数据配置
    if annotations is None:
        data_info = load_existing_data_config()
        annotations = data_info['train_annotations'] if shuffle else data_info['val_annotations']
        img_root = data_info['train_root'] if shuffle else data_info['val_root']
        input_size = data_info['input_size']
        classes = data_info['classes']
        aug_enabled = data_info['aug_enabled'] and shuffle  # 验证集不增强
    else:
        # 如果提供了注解，使用默认配置
        input_size = (640, 640)
        classes = None
        aug_enabled = shuffle
    
    # 创建数据集
    dataset = DetectionOnlyDataset(
        annotations=annotations,
        img_root=img_root,
        input_size=input_size,
        classes=classes,
        aug=aug_enabled,
        enh_mode='hist_eq'  # 虽然不用，但需要传递
    )
    
    # 创建数据加载器
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        collate_fn=detection_collate,
        drop_last=False
    )

def create_detection_dataloaders(training_config=None):
    """
    创建训练和验证数据加载器 - 完全复用多任务数据集的逻辑
    
    Args:
        training_config: 训练配置
        
    Returns:
        train_loader, val_loader, train_dataset, val_dataset
    """
    # 加载数据配置
    data_info = load_existing_data_config()
    
    # 训练集
    train_dataset = DetectionOnlyDataset(
        annotations=data_info['train_annotations'],
        img_root=data_info['train_root'],
        input_size=data_info['input_size'],
        classes=data_info['classes'],
        aug=data_info['aug_enabled'],
        enh_mode=data_info['enh_mode']
    )
    
    # 验证集
    val_dataset = DetectionOnlyDataset(
        annotations=data_info['val_annotations'],
        img_root=data_info['val_root'],
        input_size=data_info['input_size'],
        classes=data_info['classes'],
        aug=False,  # 验证集不增强
        enh_mode=data_info['enh_mode']
    )
    
    # 批次大小
    batch_size = training_config.get('batch_size', 4) if training_config else 4
    num_workers = data_info.get('num_workers', 4)
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        collate_fn=detection_collate,
        drop_last=False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        collate_fn=detection_collate,
        drop_last=False
    )
    
    return train_loader, val_loader, train_dataset, val_dataset