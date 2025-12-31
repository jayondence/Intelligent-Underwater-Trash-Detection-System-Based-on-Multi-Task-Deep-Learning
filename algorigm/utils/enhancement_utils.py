import cv2
import numpy as np
import torch
import torch.nn.functional as F
from configs.detection_config import Config

class ImageEnhancer:
    """图像增强工具类"""
    
    @staticmethod
    def enhance_image(image_tensor, method=None):
        """
        对Tensor图像应用增强算法
        
        Args:
            image_tensor: Tensor图像 [C, H, W]，值范围[0, 1]
            method: 增强算法，如果为None则使用Config中的设置
            
        Returns:
            增强后的Tensor图像 [C, H, W]
        """
        if method is None:
            method = Config.ENHANCEMENT_METHOD
        
        # 确保输入在[0, 1]范围内
        image_tensor = torch.clamp(image_tensor, 0, 1)
        
        # Tensor -> numpy
        img_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        
        # 转换为0-255范围
        img_np_255 = (img_np * 255).astype(np.uint8)
        
        # 应用增强算法
        if method == 'histogram_equalization':
            enhanced_np = ImageEnhancer._histogram_equalization(img_np_255)
        elif method == 'clahe':
            enhanced_np = ImageEnhancer._clahe(img_np_255)
        elif method == 'white_balance':
            enhanced_np = ImageEnhancer._white_balance(img_np_255)
        elif method == 'none':
            # 不增强，直接返回
            enhanced_np = img_np_255
        else:
            raise ValueError(f"未知的增强算法: {method}")
        
        # 转换回Tensor
        enhanced_tensor = torch.from_numpy(enhanced_np).permute(2, 0, 1).float() / 255.0
        
        # 确保输出在[0, 1]范围内
        enhanced_tensor = torch.clamp(enhanced_tensor, 0, 1)
        
        return enhanced_tensor
    
    @staticmethod
    def _histogram_equalization(img_np):
        """直方图均衡化"""
        # 转换为YUV空间，对Y通道均衡化
        img_yuv = cv2.cvtColor(img_np, cv2.COLOR_RGB2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        
        # 转换回RGB
        enhanced_np = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        
        return enhanced_np
    
    @staticmethod
    def _clahe(img_np):
        """CLAHE增强"""
        img_yuv = cv2.cvtColor(img_np, cv2.COLOR_RGB2YUV)
        
        # 创建CLAHE对象
        clahe = cv2.createCLAHE(
            clipLimit=Config.CLAHE_CLIP_LIMIT,
            tileGridSize=Config.CLAHE_GRID_SIZE
        )
        img_yuv[:,:,0] = clahe.apply(img_yuv[:,:,0])
        
        enhanced_np = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
        return enhanced_np
    
    @staticmethod
    def _white_balance(img_np):
        """白平衡"""
        # 使用灰度世界算法
        result = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        avg_a = np.average(result[:,:,1])
        avg_b = np.average(result[:,:,2])
        result[:,:,1] = result[:,:,1] - ((avg_a - 128) * (result[:,:,0] / 255.0) * 1.1)
        result[:,:,2] = result[:,:,2] - ((avg_b - 128) * (result[:,:,0] / 255.0) * 1.1)
        enhanced_np = cv2.cvtColor(result, cv2.COLOR_LAB2RGB)
        
        return enhanced_np
    
    @staticmethod
    def batch_enhance(images, method=None, device=None):
        """
        批量增强图像
        
        Args:
            images: 图像Tensor列表或批次Tensor
            method: 增强算法
            device: 输出设备，None则与输入第一个图像相同
            
        Returns:
            增强后的图像列表或批次Tensor
        """
        if isinstance(images, list) and len(images) > 0:
            # 确定设备
            if device is None:
                device = images[0].device
            
            enhanced_images = []
            for img in images:
                # 确保图像在CPU上进行处理（OpenCV需要CPU数据）
                img_cpu = img.cpu()
                enhanced_img = ImageEnhancer.enhance_image(img_cpu, method)
                # 移回原设备
                enhanced_img = enhanced_img.to(device)
                enhanced_images.append(enhanced_img)
            return enhanced_images
        elif isinstance(images, torch.Tensor) and images.dim() == 4:
            # 批次Tensor处理
            if device is None:
                device = images.device
            
            batch_size = images.shape[0]
            enhanced_images = []
            for i in range(batch_size):
                img_cpu = images[i].cpu()
                enhanced_img = ImageEnhancer.enhance_image(img_cpu, method)
                enhanced_img = enhanced_img.to(device)
                enhanced_images.append(enhanced_img)
            return torch.stack(enhanced_images, dim=0)
        else:
            raise ValueError("不支持的输入格式")


# 测试函数
def test_enhancement():
    """测试增强算法"""
    dummy_img = torch.rand(3, 256, 256)
    
    print("测试不同增强算法:")
    methods = ['histogram_equalization', 'clahe', 'white_balance']
    
    for method in methods:
        enhanced = ImageEnhancer.enhance_image(dummy_img, method)
        print(f"{method}: 输入形状 {dummy_img.shape}, 输出形状 {enhanced.shape}")
    
    # 测试批量增强
    batch_imgs = [torch.rand(3, 256, 256) for _ in range(3)]
    enhanced_batch = ImageEnhancer.batch_enhance(batch_imgs, 'histogram_equalization')
    print(f"\n批量增强: 输入 {len(batch_imgs)} 张, 输出 {len(enhanced_batch)} 张")

if __name__ == "__main__":
    test_enhancement()