import torch
import os

class EnhancementConfig:
    """增强头预训练配置文件（方案C：冻结ResNet-FPN）"""
    
    # ========== 数据路径 ==========
    UIEB_DATA_DIR = "data/UIEB"
    RAW_IMAGES_DIR = os.path.join(UIEB_DATA_DIR, "raw")
    REFERENCE_IMAGES_DIR = os.path.join(UIEB_DATA_DIR, "reference")
    
    # ========== 训练参数 ==========
    BATCH_SIZE = 8
    NUM_EPOCHS = 2
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    
    # 输入图像尺寸（需要与多任务模型保持一致）
    IMAGE_SIZE = (270, 480)  # 与Faster R-CNN的输入尺寸一致
    
    # ========== 设备 ==========
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4
    
    # ========== 保存路径 ==========
    ENHANCEMENT_SAVE_DIR = "enhancement_checkpoints"
    ENHANCEMENT_MODEL_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_model.pth")
    ENHANCEMENT_BEST_MODEL_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_model_best.pth")
    
    # 增强头权重保存路径（关键：与多任务模型兼容）
    ENHANCEMENT_HEAD_WEIGHTS_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_head_pretrained.pth")
    ENHANCEMENT_HEAD_BEST_WEIGHTS_PATH = os.path.join(ENHANCEMENT_SAVE_DIR, "enhancement_head_pretrained_best.pth")
    
    # ========== 模型配置 ==========
    # 使用与多任务模型完全相同的backbone配置
    BACKBONE_NAME = "resnet50_fpn"  # 必须与多任务模型一致
    FREEZE_BACKBONE = True  # 冻结backbone，只训练增强头
    USE_SIMPLE_ENHANCEMENT_HEAD = False  # 使用简化增强头结构
    USE_LIGHT_ADAPTER = False  # 使用轻量适配器模块
    
    # ========== 训练控制 ==========
    EARLY_STOPPING_PATIENCE = 15  # 早停耐心值
    VALIDATION_SPLIT = 0.1
    
    # 损失函数配置
    LOSS_TYPE = "l1"  # "l1" 或 "l2"
    USE_PERCEPTUAL_LOSS = True  # 是否使用感知损失
    PERCEPTUAL_LOSS_WEIGHT = 0.1  # μ参数，控制感知损失权重
    
    @classmethod
    def setup_dirs(cls):
        """创建保存目录"""
        os.makedirs(cls.ENHANCEMENT_SAVE_DIR, exist_ok=True)
        print(f"增强头保存目录: {cls.ENHANCEMENT_SAVE_DIR}")
    
    @classmethod
    def print_config(cls):
        """打印配置信息"""
        print("=" * 60)
        print("增强头预训练配置（方案C：冻结ResNet-FPN）")
        print("=" * 60)
        print(f"数据集: {cls.UIEB_DATA_DIR}")
        print(f"原始图像: {cls.RAW_IMAGES_DIR}")
        print(f"参考图像: {cls.REFERENCE_IMAGES_DIR}")
        print(f"设备: {cls.DEVICE}")
        print(f"批量大小: {cls.BATCH_SIZE}")
        print(f"训练轮数: {cls.NUM_EPOCHS}")
        print(f"学习率: {cls.LEARNING_RATE}")
        print(f"输入尺寸: {cls.IMAGE_SIZE}")
        print(f"Backbone: {cls.BACKBONE_NAME}")
        print(f"冻结Backbone: {cls.FREEZE_BACKBONE}")
        print(f"损失类型: {cls.LOSS_TYPE}")
        print(f"使用感知损失: {cls.USE_PERCEPTUAL_LOSS}")
        print("=" * 60)