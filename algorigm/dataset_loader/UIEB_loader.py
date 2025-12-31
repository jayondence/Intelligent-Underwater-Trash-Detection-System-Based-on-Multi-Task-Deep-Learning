import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
import numpy as np
import glob
import random
import cv2
from typing import Tuple, Optional, Callable
from configs.enhancement_config import EnhancementConfig


class UIEBDataset(Dataset):
    """
    简化的UIEB数据集加载器
    只做基本的resize和增强，不做复杂裁剪
    """
    
    def __init__(self, 
                 root_dir: str,
                 mode: str = 'train',  # 'train' 或 'val'
                 transform: Optional[Callable] = None):
        """
        初始化数据集
        
        Args:
            root_dir: 数据集根目录
            mode: 'train' 或 'val'
            transform: 图像变换（如果为None，使用默认变换）
        """
        self.root_dir = root_dir
        self.mode = mode
        
        # 设置默认变换
        if transform is None:
            self.transform = self._get_default_transform()
        else:
            self.transform = transform
            
        # 加载图像路径
        self.raw_images, self.ref_images = self._load_image_paths()
        
        # 划分训练集和验证集
        self._split_dataset(EnhancementConfig.TRAIN_RATIO)
        
        print(f"UIEB数据集加载完成: {mode}模式, 共{len(self.raw_images)}张图像")
    
    def _load_image_paths(self) -> Tuple[list, list]:
        """加载图像路径"""
        # 首先尝试使用配置中的路径
        raw_dir = EnhancementConfig.RAW_IMAGES_DIR
        ref_dir = EnhancementConfig.REFERENCE_IMAGES_DIR
        
        if not os.path.exists(raw_dir) or not os.path.exists(ref_dir):
            # 如果配置路径不存在，尝试使用root_dir下的结构
            raw_dir = os.path.join(self.root_dir, 'raw')
            ref_dir = os.path.join(self.root_dir, 'reference')
            
            if not os.path.exists(raw_dir) or not os.path.exists(ref_dir):
                raise ValueError(f"数据集目录结构不正确。请确保存在 '{raw_dir}' 和 '{ref_dir}' 文件夹")
        
        # 获取所有图像文件
        raw_images = sorted([f for f in os.listdir(raw_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        ref_images = sorted([f for f in os.listdir(ref_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        # 检查文件对应关系
        if len(raw_images) != len(ref_images):
            print(f"警告: 原始图像数量({len(raw_images)})与参考图像数量({len(ref_images)})不匹配")
        
        # 构建完整路径
        raw_paths = [os.path.join(raw_dir, f) for f in raw_images]
        ref_paths = [os.path.join(ref_dir, f) for f in ref_images]
        
        return raw_paths, ref_paths
    
    def _split_dataset(self, train_ratio: float):
        """划分训练集和验证集"""
        total_size = len(self.raw_images)
        indices = list(range(total_size))
        random.shuffle(indices)
        
        split_idx = int(total_size * train_ratio)
        
        if self.mode == 'train':
            self.indices = indices[:split_idx]
        else:
            self.indices = indices[split_idx:]
            
        # 更新图像路径列表
        self.raw_images = [self.raw_images[i] for i in self.indices]
        self.ref_images = [self.ref_images[i] for i in self.indices]
    
    def _resize_to_target_wrapper(self, img: np.ndarray) -> np.ndarray:
        """包装_resize_to_target函数，用于替换lambda"""
        target_height, target_width = EnhancementConfig.IMAGE_SIZE
        return self._resize_to_target(img, target_height, target_width)
    
    def _get_default_transform(self):
        """获取默认的图像变换"""
        # 使用配置中的IMAGE_SIZE
        target_height, target_width = EnhancementConfig.IMAGE_SIZE
        
        transform_list = []
        
        # 第一步：Resize到配置的尺寸
        transform_list.append(
            transforms.Lambda(self._resize_to_target_wrapper)
        )
        
        # 第二步：数据增强（仅在训练时）
        if self.mode == 'train' and EnhancementConfig.USE_AUGMENTATION:
            transform_list.append(
                transforms.Lambda(self._apply_augmentation)
            )
        
        # 第三步：转换为Tensor
        transform_list.append(transforms.ToTensor())
        
        # 第四步：可选归一化
        if EnhancementConfig.NORMALIZE:
            transform_list.append(
                transforms.Normalize(
                    mean=EnhancementConfig.NORM_MEAN,
                    std=EnhancementConfig.NORM_STD
                )
            )
        
        return transforms.Compose(transform_list)
    
    def _resize_to_target(self, img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        """调整图像到目标尺寸"""
        # 使用高质量插值
        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    
    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """应用数据增强（占位符，真正的增强在 __getitem__ 中处理）"""
        return img
    
    def _augment_pair(self, raw_img: np.ndarray, ref_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """对图像对应用相同的数据增强"""
        if not EnhancementConfig.USE_AUGMENTATION or self.mode != 'train':
            return raw_img, ref_img
        
        # 随机水平翻转
        if random.random() < EnhancementConfig.AUGMENTATION_PROB:
            raw_img = cv2.flip(raw_img, 1)
            ref_img = cv2.flip(ref_img, 1)
        
        # 随机垂直翻转
        if random.random() < EnhancementConfig.AUGMENTATION_PROB:
            raw_img = cv2.flip(raw_img, 0)
            ref_img = cv2.flip(ref_img, 0)
        
        # 随机旋转90度（注意：270×480旋转后变为480×270）
        if random.random() < EnhancementConfig.AUGMENTATION_PROB:
            k = random.randint(1, 3)
            raw_img = np.rot90(raw_img, k).copy()
            ref_img = np.rot90(ref_img, k).copy()
        
        # 随机调整亮度、对比度（只对原始图像）
        if random.random() < EnhancementConfig.AUGMENTATION_PROB:
            alpha = random.uniform(0.8, 1.2)  # 对比度
            beta = random.uniform(-10, 10)    # 亮度
            raw_img = cv2.convertScaleAbs(raw_img, alpha=alpha, beta=beta)
        
        return raw_img, ref_img
    
    def __len__(self) -> int:
        return len(self.raw_images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取一对图像"""
        raw_path = self.raw_images[idx]
        ref_path = self.ref_images[idx]
        
        try:
            # 使用OpenCV加载图像
            if EnhancementConfig.USE_CV_LOADING:
                raw_img = cv2.imread(raw_path)
                ref_img = cv2.imread(ref_path)
                
                if raw_img is None or ref_img is None:
                    raise ValueError(f"无法加载图像: {raw_path} 或 {ref_path}")
                
                # BGR to RGB
                raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
                ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
            else:
                # 备用：使用PIL加载
                from PIL import Image
                raw_img = np.array(Image.open(raw_path).convert("RGB"))
                ref_img = np.array(Image.open(ref_path).convert("RGB"))
        
        except Exception as e:
            print(f"加载图像失败: {e}")
            # 返回随机数据作为fallback
            h, w = EnhancementConfig.IMAGE_SIZE
            dummy_img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            raw_img = ref_img = dummy_img
        
        # 应用相同的数据增强
        raw_img, ref_img = self._augment_pair(raw_img, ref_img)
        
        # 应用变换（包括resize和ToTensor）
        raw_tensor = self.transform(raw_img)
        ref_tensor = self.transform(ref_img)
        
        return raw_tensor, ref_tensor


def get_enhancement_dataloaders():
    """获取数据加载器"""
    
    # 创建数据集
    train_dataset = UIEBDataset(
        root_dir=EnhancementConfig.UIEB_DATA_DIR,
        mode='train'
    )
    
    val_dataset = UIEBDataset(
        root_dir=EnhancementConfig.UIEB_DATA_DIR,
        mode='val'
    )
    
    print(f"训练集: {len(train_dataset)} 张图像")
    print(f"验证集: {len(val_dataset)} 张图像")
    print(f"输入尺寸: {EnhancementConfig.IMAGE_SIZE[0]}×{EnhancementConfig.IMAGE_SIZE[1]}")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=EnhancementConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=EnhancementConfig.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=EnhancementConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=EnhancementConfig.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader


# 测试函数
def test_dataset():
    """测试数据集"""
    print("测试enhancement数据集...")
    
    train_loader, val_loader = get_enhancement_dataloaders()
    
    # 测试一个批次
    for batch_idx, (raw_imgs, ref_imgs) in enumerate(train_loader):
        print(f"\n批次 {batch_idx + 1}:")
        print(f"  原始图像形状: {raw_imgs.shape}")  # [B, 3, H, W]
        print(f"  参考图像形状: {ref_imgs.shape}")
        print(f"  像素值范围: [{raw_imgs.min():.3f}, {raw_imgs.max():.3f}]")
        
        if batch_idx == 0:
            # 检查尺寸是否符合配置
            expected_h, expected_w = EnhancementConfig.IMAGE_SIZE
            actual_h, actual_w = raw_imgs.shape[2], raw_imgs.shape[3]
            
            if actual_h == expected_h and actual_w == expected_w:
                print(f"✅ 尺寸正确: {actual_h}×{actual_w}")
            else:
                print(f"❌ 尺寸不匹配: 期望 {expected_h}×{expected_w}, 实际 {actual_h}×{actual_w}")
        
        if batch_idx >= 2:  # 只测试前3个批次
            break
    
    print("\n✅ 数据集测试成功！")


if __name__ == "__main__":
    test_dataset()