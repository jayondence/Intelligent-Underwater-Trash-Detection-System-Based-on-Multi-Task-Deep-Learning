# enhancement_config.py
import torch
import os

class EnhancementConfig:
    """增强头预训练配置文件 - 修复版（包含数据增强配置）"""
    
    # ========== 数据路径 ==========
    UIEB_DATA_DIR = "data/UIEB"
    RAW_IMAGES_DIR = os.path.join(UIEB_DATA_DIR, "raw")
    REFERENCE_IMAGES_DIR = os.path.join(UIEB_DATA_DIR, "reference")
    
    # ========== 训练参数 ==========
    BATCH_SIZE = 8
    NUM_EPOCHS = 2  # 你可以根据需要调整
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    
    # 输入图像尺寸（需要与多任务模型保持一致）
    IMAGE_SIZE = (270, 480)  # 与Faster R-CNN的输入尺寸一致
    
    # ========== 设备与性能 ==========
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4
    USE_MIXED_PRECISION = True  # 混合精度训练，减少显存使用
    
    # ========== 保存路径 ==========
    ENHANCEMENT_SAVE_DIR = "enhancement_checkpoints"
    ENHANCEMENT_MODEL_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_model.pth")
    ENHANCEMENT_BEST_MODEL_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_model_best.pth")
    
    # 增强头权重保存路径（关键：与多任务模型兼容）
    ENHANCEMENT_HEAD_WEIGHTS_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_head_pretrained.pth")
    ENHANCEMENT_HEAD_BEST_WEIGHTS_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_head_pretrained_best.pth")
    
    # ========== 数据加载与增强配置 ==========
    USE_CV_LOADING = True  # 使用OpenCV加载图像（支持更多格式）
    TRAIN_RATIO = 0.8  # 训练集比例
    
    # 数据增强配置（修复缺失的属性）
    USE_AUGMENTATION = True  # 是否使用数据增强
    AUGMENTATION_PROB = 0.5  # 数据增强应用概率
    
    # 归一化配置（与UIEB数据集保持一致）
    NORMALIZE = False  # 不使用ImageNet归一化，保持[0,1]范围
    NORM_MEAN = [0.5, 0.5, 0.5]  # 归一化均值
    NORM_STD = [0.5, 0.5, 0.5]   # 归一化标准差
    
    # ========== 模型架构配置 ==========
    # 使用与多任务模型完全相同的backbone配置
    BACKBONE_NAME = "resnet50_fpn"  # 必须与多任务模型一致
    FREEZE_BACKBONE = True  # 冻结backbone，只训练增强头
    USE_SIMPLE_ENHANCEMENT_HEAD = False  # 使用自适应U-Net增强头
    USE_LIGHT_ADAPTER = False  # 使用标准适配器模块
    
    # ========== 高清旁路配置 ==========
    USE_HR_BYPASS = True  # 是否启用高分辨率旁路
    HR_BYPASS_RESOLUTION = "H/2"  # 旁路保持的分辨率："H"（原始）或 "H/2"（推荐）
    HR_BYPASS_CHANNELS = 32  # 轻量化：输出通道数
    
    # ========== 训练控制 ==========
    EARLY_STOPPING_PATIENCE = 15  # 早停耐心值
    VALIDATION_SPLIT = 0.1  # 验证集比例
    
    # ========== 损失函数配置（统一接口） ==========
    # 基础损失
    LOSS_TYPE = "l1"  # "l1", "l2", "smooth_l1"
    
    # 感知损失配置
    USE_PERCEPTUAL_LOSS = True  # 是否使用感知损失
    PERCEPTUAL_LOSS_WEIGHT = 1.0  # 感知损失权重
    
    # 梯度损失配置（新增）
    USE_GRADIENT_LOSS = True  # 是否使用梯度损失
    GRADIENT_LOSS_WEIGHT = 0.5  # 梯度损失权重
    
    # 感知损失使用的VGG层（增强版包含更多浅层）
    VGG_LAYERS = ['relu1_2', 'relu2_2', 'relu3_3'] if USE_PERCEPTUAL_LOSS else []
    
    # ========== 性能优化配置 ==========
    GRADIENT_CLIP_NORM = 1.0  # 梯度裁剪
    USE_GRADIENT_ACCUMULATION = False  # 是否使用梯度累积
    GRADIENT_ACCUMULATION_STEPS = 2 if USE_GRADIENT_ACCUMULATION else 1
    
    @classmethod
    def setup_dirs(cls):
        """创建保存目录"""
        os.makedirs(cls.ENHANCEMENT_SAVE_DIR, exist_ok=True)
        print(f"增强头保存目录: {cls.ENHANCEMENT_SAVE_DIR}")
    
    @classmethod
    def print_config(cls):
        """打印配置信息 - 详细版"""
        print("=" * 60)
        print("增强头预训练配置 - 修复版（包含数据增强）")
        print("=" * 60)
        print(f"数据集路径:")
        print(f"  原始图像: {cls.RAW_IMAGES_DIR}")
        print(f"  参考图像: {cls.REFERENCE_IMAGES_DIR}")
        print(f"训练参数:")
        print(f"  批量大小: {cls.BATCH_SIZE}")
        print(f"  训练轮数: {cls.NUM_EPOCHS}")
        print(f"  学习率: {cls.LEARNING_RATE}")
        print(f"  输入尺寸: {cls.IMAGE_SIZE}")
        print(f"设备: {cls.DEVICE}")
        if cls.USE_MIXED_PRECISION:
            print(f"  混合精度训练: 启用")
        
        print(f"\n数据加载配置:")
        print(f"  使用OpenCV加载: {cls.USE_CV_LOADING}")
        print(f"  训练集比例: {cls.TRAIN_RATIO}")
        print(f"  数据增强: {cls.USE_AUGMENTATION} (概率: {cls.AUGMENTATION_PROB})")
        print(f"  归一化: {cls.NORMALIZE}")
        if cls.NORMALIZE:
            print(f"  归一化均值: {cls.NORM_MEAN}")
            print(f"  归一化标准差: {cls.NORM_STD}")
        
        print(f"\n模型架构:")
        print(f"  Backbone: {cls.BACKBONE_NAME}")
        print(f"  冻结Backbone: {cls.FREEZE_BACKBONE}")
        print(f"  使用简化增强头: {cls.USE_SIMPLE_ENHANCEMENT_HEAD}")
        print(f"  使用轻量适配器: {cls.USE_LIGHT_ADAPTER}")
        
        print(f"\n高清旁路配置:")
        print(f"  启用高清旁路: {cls.USE_HR_BYPASS}")
        if cls.USE_HR_BYPASS:
            print(f"  旁路分辨率: {cls.HR_BYPASS_RESOLUTION}")
            print(f"  旁路通道数: {cls.HR_BYPASS_CHANNELS}")
            if cls.HR_BYPASS_RESOLUTION == "H/2":
                print(f"  信息保留: 75% (相比ResNet的25%大幅提升)")
            else:
                print(f"  信息保留: 100% (原始分辨率)")
        
        print(f"\n损失函数配置:")
        print(f"  基础损失: {cls.LOSS_TYPE}")
        print(f"  感知损失: {cls.USE_PERCEPTUAL_LOSS} (权重: {cls.PERCEPTUAL_LOSS_WEIGHT})")
        print(f"  梯度损失: {cls.USE_GRADIENT_LOSS} (权重: {cls.GRADIENT_LOSS_WEIGHT})")
        if cls.USE_PERCEPTUAL_LOSS:
            print(f"  VGG层: {cls.VGG_LAYERS}")
        
        print(f"\n性能优化:")
        print(f"  梯度裁剪: {cls.GRADIENT_CLIP_NORM}")
        print(f"  梯度累积: {cls.USE_GRADIENT_ACCUMULATION} (步数: {cls.GRADIENT_ACCUMULATION_STEPS})")
        
        print(f"\n保存路径:")
        print(f"  完整模型: {cls.ENHANCEMENT_MODEL_PATH}")
        print(f"  增强头权重: {cls.ENHANCEMENT_HEAD_WEIGHTS_PATH}")
        print("=" * 60)
    
    @classmethod
    def get_data_augmentation_config(cls):
        """获取数据增强配置"""
        return {
            'use_augmentation': cls.USE_AUGMENTATION,
            'augmentation_prob': cls.AUGMENTATION_PROB,
            'normalize': cls.NORMALIZE,
            'norm_mean': cls.NORM_MEAN,
            'norm_std': cls.NORM_STD
        }
    
    @classmethod
    def get_hr_bypass_config(cls):
        """获取高清旁路配置字典"""
        return {
            'use_hr_bypass': cls.USE_HR_BYPASS,
            'resolution': cls.HR_BYPASS_RESOLUTION,
            'channels': cls.HR_BYPASS_CHANNELS
        }
    
    @classmethod
    def get_loss_config(cls):
        """获取损失函数配置字典"""
        return {
            'loss_type': cls.LOSS_TYPE,
            'use_perceptual_loss': cls.USE_PERCEPTUAL_LOSS,
            'perceptual_weight': cls.PERCEPTUAL_LOSS_WEIGHT,
            'use_gradient_loss': cls.USE_GRADIENT_LOSS,
            'gradient_weight': cls.GRADIENT_LOSS_WEIGHT,
            'vgg_layers': cls.VGG_LAYERS
        }
    
    @classmethod
    def get_data_loader_config(cls):
        """获取数据加载器配置"""
        return {
            'use_cv_loading': cls.USE_CV_LOADING,
            'train_ratio': cls.TRAIN_RATIO,
            'image_size': cls.IMAGE_SIZE,
            'batch_size': cls.BATCH_SIZE,
            'num_workers': cls.NUM_WORKERS
        }
    
    @classmethod
    def get_performance_mode(cls):
        """根据配置推断性能模式"""
        if not cls.USE_HR_BYPASS:
            return "FAST"  # 快速模式
        elif cls.HR_BYPASS_RESOLUTION == "H/2" and cls.HR_BYPASS_CHANNELS <= 32:
            return "BALANCED"  # 平衡模式
        elif cls.HR_BYPASS_RESOLUTION == "H":
            return "QUALITY"  # 质量模式
        else:
            return "CUSTOM"  # 自定义模式
    
    @classmethod
    def estimate_computation_cost(cls):
        """估算计算开销（简化版）"""
        base_flops = 4.8  # 基础模型约4.8 GFLOPs
        
        if cls.USE_HR_BYPASS:
            if cls.HR_BYPASS_RESOLUTION == "H/2":
                hr_flops = 0.15  # H/2旁路约0.15 GFLOPs
                total_flops = base_flops + hr_flops
                increase_pct = (hr_flops / base_flops) * 100
                return total_flops, increase_pct
            else:  # "H"
                hr_flops = 0.3  # H分辨率旁路约0.3 GFLOPs
                total_flops = base_flops + hr_flops
                increase_pct = (hr_flops / base_flops) * 100
                return total_flops, increase_pct
        else:
            return base_flops, 0.0

# ========== 预定义配置模式 ==========

class FastConfig(EnhancementConfig):
    """快速模式配置：关闭高清旁路，最快速度"""
    USE_HR_BYPASS = False
    USE_PERCEPTUAL_LOSS = False
    USE_GRADIENT_LOSS = False
    USE_AUGMENTATION = False  # 快速模式下关闭数据增强
    
    @classmethod
    def print_config(cls):
        super().print_config()
        print("\n⚠️  模式: FAST (快速推理)")
        print(f"   预计推理时间: 基准速度")
        print(f"   预计质量: 基础水平")

class BalancedConfig(EnhancementConfig):
    """平衡模式配置：轻量高清旁路，质量/速度平衡（推荐）"""
    USE_HR_BYPASS = True
    HR_BYPASS_RESOLUTION = "H/2"
    HR_BYPASS_CHANNELS = 32
    USE_PERCEPTUAL_LOSS = True
    PERCEPTUAL_LOSS_WEIGHT = 1.0
    USE_GRADIENT_LOSS = True
    GRADIENT_LOSS_WEIGHT = 0.5
    USE_AUGMENTATION = True  # 平衡模式下启用数据增强
    AUGMENTATION_PROB = 0.5
    
    @classmethod
    def print_config(cls):
        super().print_config()
        total_flops, increase = cls.estimate_computation_cost()
        print(f"\n⚖️  模式: BALANCED (质量/速度平衡)")
        print(f"   预计计算开销: {total_flops:.1f} GFLOPs (+{increase:.1f}%)")
        print(f"   预计推理时间: 约增加30-50%")
        print(f"   预计质量提升: 显著")

class QualityConfig(EnhancementConfig):
    """质量模式配置：完整高清旁路，最佳质量"""
    USE_HR_BYPASS = True
    HR_BYPASS_RESOLUTION = "H"  # 原始分辨率
    HR_BYPASS_CHANNELS = 32
    USE_PERCEPTUAL_LOSS = True
    PERCEPTUAL_LOSS_WEIGHT = 1.5  # 更高权重
    USE_GRADIENT_LOSS = True
    GRADIENT_LOSS_WEIGHT = 0.8   # 更高权重
    USE_AUGMENTATION = True  # 质量模式下启用数据增强
    AUGMENTATION_PROB = 0.7  # 更高的增强概率
    
    @classmethod
    def print_config(cls):
        super().print_config()
        total_flops, increase = cls.estimate_computation_cost()
        print(f"\n🏆  模式: QUALITY (最佳质量)")
        print(f"   预计计算开销: {total_flops:.1f} GFLOPs (+{increase:.1f}%)")
        print(f"   预计推理时间: 约增加80-120%")
        print(f"   预计质量提升: 最大化")

# ========== 使用示例 ==========
def create_config(mode="balanced"):
    """根据模式创建配置"""
    if mode.lower() == "fast":
        return FastConfig
    elif mode.lower() == "quality":
        return QualityConfig
    else:  # balanced 或 default
        return BalancedConfig

if __name__ == "__main__":
    # 测试不同配置模式
    print("测试不同配置模式:\n")
    
    for mode_name, config_class in [("快速", FastConfig), ("平衡", BalancedConfig), ("质量", QualityConfig)]:
        print(f"\n{mode_name}模式配置:")
        config_class.print_config()
        print()