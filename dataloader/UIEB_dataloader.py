import os
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import random
import cv2
import numpy as np
from typing import Tuple, Optional, Callable

class UIEBDataset(Dataset):
    """
    UIEB水下图像增强数据集加载器
    
    数据集结构:
        UIEB/
            raw/          # 原始水下图像
            reference/    # 参考图像（增强目标）
    """
    
    def __init__(self, 
                 root_dir: str,
                 transform: Optional[Callable] = None,
                 mode: str = 'train',
                 train_ratio: float = 0.8,
                 patch_size: int = 256,
                 augment: bool = True):
        """
        初始化UIEB数据集
        
        Args:
            root_dir: 数据集根目录
            transform: 图像变换
            mode: 'train' 或 'val'
            train_ratio: 训练集比例
            patch_size: 训练时裁剪的patch大小
            augment: 是否进行数据增强
        """
        self.root_dir = root_dir
        self.mode = mode
        self.patch_size = patch_size
        self.augment = augment and mode == 'train'
        
        # 设置默认的图像变换
        if transform is None:
            self.transform = self._get_default_transform()
        else:
            self.transform = transform
            
        # 加载图像路径
        self.raw_images, self.ref_images = self._load_image_paths()
        
        # 划分训练集和验证集
        self._split_dataset(train_ratio)
        
        print(f"UIEB数据集加载完成: {mode}模式, 共{len(self.raw_images)}张图像")
        
    def _load_image_paths(self) -> Tuple[list, list]:
        """加载原始图像和参考图像的路径"""
        raw_dir = os.path.join(self.root_dir, 'raw')
        ref_dir = os.path.join(self.root_dir, 'reference')
        
        if not os.path.exists(raw_dir) or not os.path.exists(ref_dir):
            raise ValueError(f"数据集目录结构不正确。请确保存在 '{raw_dir}' 和 '{ref_dir}' 文件夹")
        
        # 获取所有图像文件
        raw_images = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        ref_images = sorted([f for f in os.listdir(ref_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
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
    
    def _get_default_transform(self) -> transforms.Compose:
        """获取默认的图像变换"""
        return transforms.Compose([
            transforms.ToTensor(),  # 会自动将像素值归一化到[0,1]
        ])
    
    def _random_crop(self, raw_img: np.ndarray, ref_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """随机裁剪一对图像 - 带调试信息的完全安全版本"""
        h, w = raw_img.shape[:2]
        
        # 调试信息：记录输入尺寸
        #print(f"🔍 调试_random_crop: 输入尺寸 {h}x{w}, patch_size={self.patch_size}")
        
        # 如果图像尺寸小于或等于裁剪尺寸，直接调整大小
        if h <= self.patch_size or w <= self.patch_size:
            #print(f"⚠ 图像尺寸过小或等于裁剪尺寸: {h}x{w} <= {self.patch_size}")
            # 使用最小尺寸调整，保持宽高比
            scale = max(self.patch_size / h, self.patch_size / w)
            new_h, new_w = int(h * scale), int(w * scale)
            #print(f"  调整后尺寸: {new_h}x{new_w}")
            
            raw_img = cv2.resize(raw_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            ref_img = cv2.resize(ref_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            h, w = new_h, new_w
        
        # 安全裁剪：确保有足够的空间进行随机裁剪
        available_height = max(0, h - self.patch_size)
        available_width = max(0, w - self.patch_size)
        
        #print(f"  可用裁剪范围: 高度 {available_height}, 宽度 {available_width}")
        
        if available_height == 0:
            top = 0
            #print(f"  高度方向无法随机裁剪，使用 top=0")
        else:
            top = random.randint(0, available_height)
            #print(f"  随机选择 top={top}")
            
        if available_width == 0:
            left = 0
            #print(f"  宽度方向无法随机裁剪，使用 left=0")
        else:
            left = random.randint(0, available_width)
            #print(f"  随机选择 left={left}")
        
        # 执行裁剪
        raw_crop = raw_img[top:top+self.patch_size, left:left+self.patch_size]
        ref_crop = ref_img[top:top+self.patch_size, left:left+self.patch_size]
        
        #print(f"  裁剪后尺寸: {raw_crop.shape[0]}x{raw_crop.shape[1]}")
        
        # 确保输出尺寸正确（双重保险）
        if raw_crop.shape[0] != self.patch_size or raw_crop.shape[1] != self.patch_size:
            #print(f"⚠ 裁剪后尺寸不匹配，强制调整: {raw_crop.shape} -> {self.patch_size}x{self.patch_size}")
            raw_crop = cv2.resize(raw_crop, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
            ref_crop = cv2.resize(ref_crop, (self.patch_size, self.patch_size), interpolation=cv2.INTER_CUBIC)
        
        #print(f"✅ 最终输出尺寸: {raw_crop.shape[0]}x{raw_crop.shape[1]}")
        return raw_crop, ref_crop
    
    def _augment_images(self, raw_img: np.ndarray, ref_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """数据增强"""
        if random.random() > 0.5:
            # 水平翻转
            raw_img = cv2.flip(raw_img, 1)
            ref_img = cv2.flip(ref_img, 1)
            
        if random.random() > 0.5:
            # 垂直翻转
            raw_img = cv2.flip(raw_img, 0)
            ref_img = cv2.flip(ref_img, 0)
            
        if random.random() > 0.5:
            # 随机旋转90度
            k = random.randint(1, 3)
            raw_img = np.rot90(raw_img, k).copy()
            ref_img = np.rot90(ref_img, k).copy()
            
        # 随机调整亮度、对比度
        if random.random() > 0.5:
            alpha = random.uniform(0.8, 1.2)  # 对比度
            beta = random.uniform(-10, 10)    # 亮度
            raw_img = cv2.convertScaleAbs(raw_img, alpha=alpha, beta=beta)
            
        return raw_img, ref_img
    
    def __len__(self) -> int:
        return len(self.raw_images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取一对图像（原始图像, 参考图像）- 修复验证集尺寸问题
        """
        raw_path = self.raw_images[idx]
        ref_path = self.ref_images[idx]
        
        # 加载图像
        try:
            raw_img = cv2.imread(raw_path)
            ref_img = cv2.imread(ref_path)
            
            if raw_img is None or ref_img is None:
                raise ValueError(f"无法加载图像: {raw_path} 或 {ref_path}")
                
            # BGR to RGB
            raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
            ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
            
        except Exception as e:
            print(f"加载图像失败: {e}")
            # 返回随机数据作为fallback
            dummy_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
            return self.transform(dummy_img), self.transform(dummy_img)
        
        # 训练时的随机裁剪
        if self.mode == 'train' and self.patch_size > 0:
            raw_img, ref_img = self._random_crop(raw_img, ref_img)
        
        # 验证时的尺寸统一（重要！）
        elif self.mode == 'val':
            # 将验证集图像调整到统一尺寸
            raw_img, ref_img = self._resize_val_images(raw_img, ref_img)
        
        # 数据增强
        if self.augment:
            raw_img, ref_img = self._augment_images(raw_img, ref_img)
        
        # 应用变换
        raw_tensor = self.transform(raw_img)
        ref_tensor = self.transform(ref_img)
        
        return raw_tensor, ref_tensor

    def _resize_val_images(self, raw_img: np.ndarray, ref_img: np.ndarray, target_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """调整验证集图像到统一尺寸 - 使用中心裁剪确保尺寸一致"""
        h, w = raw_img.shape[:2]
        
        # 计算调整比例，保持宽高比
        scale = min(target_size / h, target_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        # 调整尺寸
        raw_resized = cv2.resize(raw_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        ref_resized = cv2.resize(ref_img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # 中心裁剪到固定尺寸
        start_h = (new_h - target_size) // 2
        start_w = (new_w - target_size) // 2
        
        # 如果调整后的尺寸小于目标尺寸，先填充再裁剪
        if new_h < target_size or new_w < target_size:
            # 填充到至少目标尺寸
            pad_h = max(0, target_size - new_h)
            pad_w = max(0, target_size - new_w)
            raw_resized = cv2.copyMakeBorder(raw_resized, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            ref_resized = cv2.copyMakeBorder(ref_resized, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
            new_h, new_w = raw_resized.shape[:2]
            start_h = (new_h - target_size) // 2
            start_w = (new_w - target_size) // 2
        
        # 执行中心裁剪
        raw_crop = raw_resized[start_h:start_h+target_size, start_w:start_w+target_size]
        ref_crop = ref_resized[start_h:start_h+target_size, start_w:start_w+target_size]
        
        return raw_crop, ref_crop


def create_uieb_dataloaders(root_dir: str,
                           batch_size: int = 8,
                           patch_size: int = 256,
                           num_workers: int = 4,
                           train_ratio: float = 0.8) -> Tuple[DataLoader, DataLoader]:
    """
    创建UIEB数据集的训练和验证DataLoader
    
    Args:
        root_dir: 数据集根目录
        batch_size: 批大小
        patch_size: 训练时裁剪大小
        num_workers: 数据加载工作进程数
        train_ratio: 训练集比例
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
    """
    
    # 训练集变换 - 包含更多的数据增强
    train_transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # 验证集变换 - 简单的中心裁剪或调整大小
    val_transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # 创建数据集
    train_dataset = UIEBDataset(
        root_dir=root_dir,
        transform=train_transform,
        mode='train',
        train_ratio=train_ratio,
        patch_size=patch_size,
        augment=True
    )
    
    val_dataset = UIEBDataset(
        root_dir=root_dir,
        transform=val_transform,
        mode='val',
        train_ratio=train_ratio,
        patch_size=0,  # 验证时不裁剪
        augment=False
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


# 测试函数
def test_uieb_dataloader():
    """测试UIEB数据加载器"""
    print("测试UIEB数据加载器...")
    
    # 假设数据集路径 - 请根据实际情况修改
    root_dir = "/path/to/your/UIEB"  # 修改为你的UIEB数据集路径
    
    if not os.path.exists(root_dir):
        print(f"⚠ 数据集路径不存在: {root_dir}")
        print("使用虚拟数据进行测试...")
        
        # 创建虚拟数据集目录结构进行测试
        root_dir = "./test_uieb_data"
        os.makedirs(os.path.join(root_dir, "raw"), exist_ok=True)
        os.makedirs(os.path.join(root_dir, "reference"), exist_ok=True)
        
        # 创建一些虚拟图像文件
        for i in range(10):
            dummy_img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(root_dir, "raw", f"raw_{i:03d}.jpg"), dummy_img)
            cv2.imwrite(os.path.join(root_dir, "reference", f"ref_{i:03d}.jpg"), dummy_img)
    
    try:
        # 创建数据加载器
        train_loader, val_loader = create_uieb_dataloaders(
            root_dir=root_dir,
            batch_size=4,
            patch_size=256,
            num_workers=0  # 测试时设为0避免多进程问题
        )
        
        print(f"训练集大小: {len(train_loader.dataset)}")
        print(f"验证集大小: {len(val_loader.dataset)}")
        print(f"训练批次数: {len(train_loader)}")
        print(f"验证批次数: {len(val_loader)}")
        
        # 测试一个批次
        print("\n测试数据批次...")
        for batch_idx, (raw_imgs, ref_imgs) in enumerate(train_loader):
            print(f"批次 {batch_idx + 1}:")
            print(f"  原始图像形状: {raw_imgs.shape}")  # [B, 3, H, W]
            print(f"  参考图像形状: {ref_imgs.shape}")  # [B, 3, H, W]
            print(f"  像素值范围: [{raw_imgs.min():.3f}, {raw_imgs.max():.3f}]")
            
            # 只测试第一个批次
            if batch_idx == 0:
                break
                
        print("✅ UIEB数据加载器测试成功！")
        
        # 清理虚拟数据
        if root_dir == "./test_uieb_data":
            import shutil
            shutil.rmtree(root_dir)
            
    except Exception as e:
        print(f"❌ 数据加载器测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_uieb_dataloader()