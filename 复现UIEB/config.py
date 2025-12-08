import torch
import os

class Config:
    """配置文件"""
    
    # 数据路径
    DATA_DIR = "data/instance_version"
    TRAIN_JSON = os.path.join(DATA_DIR, "annotations/instances_train_trashcan.json")
    VAL_JSON = os.path.join(DATA_DIR, "annotations/instances_val_trashcan.json")
    TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train")
    VAL_IMG_DIR = os.path.join(DATA_DIR, "val")
    
    # 训练参数
    BATCH_SIZE = 4
    NUM_EPOCHS = 2
    LEARNING_RATE = 0.005
    MOMENTUM = 0.9
    WEIGHT_DECAY = 0.0005
    
    # 模型参数
    NUM_CLASSES = 23  # 22个类别 + 背景
    MIN_SIZE = 800    # 输入图片最小尺寸
    MAX_SIZE = 1333   # 输入图片最大尺寸
    
    # 设备
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 4
    
    # 保存路径
    SAVE_DIR = "checkpoints"
    MODEL_SAVE_PATH = os.path.join(SAVE_DIR, "faster_rcnn_trashcan.pth")
    BEST_MODEL_PATH = os.path.join(SAVE_DIR, "faster_rcnn_trashcan_best.pth")

    # ========== 增强器配置 ==========
    # 增强算法选择
    ENHANCEMENT_METHOD = 'histogram_equalization'  # 可选: 'histogram_equalization', 'clahe', 'white_balance'
    
    # CLAHE参数
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_GRID_SIZE = (8, 8)
    
    # 白平衡参数
    WHITE_BALANCE_TEMPERATURE = 5500  # 色温
    
    # 增强损失权重
    ENHANCEMENT_LOSS_WEIGHT = 0.1
    
    # 增强头类型(False表示使用正式的增强头)
    USE_SIMPLE_ENHANCEMENT_HEAD = False
    
    # 训练阶段控制
    FREEZE_ENHANCEMENT_AT_START = True  # 开始阶段冻结增强头
    DETECTOR_ONLY_EPOCHS = 0  # 只训练检测的epoch数
    
    # 学习率差异化配置
    ENHANCEMENT_LR_MULTIPLIER = 0.01  # 增强头学习率 = 检测学习率 * 这个系数
    
    # 创建保存目录
    os.makedirs(SAVE_DIR, exist_ok=True)

    # ========== 多任务模型保存路径 ==========
    MULTI_TASK_MODEL_SAVE_PATH = os.path.join(SAVE_DIR, "multi_task_faster_rcnn.pth")
    MULTI_TASK_BEST_MODEL_PATH = os.path.join(SAVE_DIR, "multi_task_faster_rcnn_best.pth")
    MULTI_TASK_LATEST_MODEL_PATH = os.path.join(SAVE_DIR, "multi_task_faster_rcnn_latest.pth")
    
    # 是否保存增强头权重单独文件
    SAVE_ENHANCEMENT_HEAD_ONLY = False
    ENHANCEMENT_HEAD_SAVE_PATH = os.path.join(SAVE_DIR, "enhancement_head.pth")
    ENHANCEMENT_HEAD_BEST_PATH = os.path.join(SAVE_DIR, "enhancement_head_best.pth")
    
    # 推理模式配置
    INFERENCE_MODE = 'both'  # 'detection_only', 'enhancement_only', 'both'
    CONFIDENCE_THRESHOLD = 0.5  # 检测置信度阈值
    
    # 输出配置
    OUTPUT_DIR = "outputs"
    ENHANCED_IMAGES_DIR = os.path.join(OUTPUT_DIR, "enhanced_images")
    DETECTION_RESULTS_DIR = os.path.join(OUTPUT_DIR, "detection_results")
    
    @classmethod
    def setup_output_dirs(cls):
        """创建输出目录"""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.ENHANCED_IMAGES_DIR, exist_ok=True)
        os.makedirs(cls.DETECTION_RESULTS_DIR, exist_ok=True)
        print(f"输出目录已创建: {cls.OUTPUT_DIR}")
    
    # Instance版本类别名称 (根据README整理)
    CLASS_NAMES = [
        '__background__',  # 0: 背景
        'animal_crab',     # 1
        'animal_eel',      # 2
        'animal_etc',      # 3
        'animal_fish',     # 4
        'animal_shells',   # 5
        'animal_starfish', # 6
        'plant',           # 7
        'rov',             # 8
        'trash_bag',       # 9
        'trash_bottle',    # 10
        'trash_branch',    # 11
        'trash_can',       # 12
        'trash_clothing',  # 13
        'trash_container', # 14
        'trash_cup',       # 15
        'trash_net',       # 16
        'trash_pipe',      # 17
        'trash_rope',      # 18
        'trash_snack_wrapper', # 19
        'trash_tarp',      # 20
        'trash_unknown_instance', # 21
        'trash_wreckage'   # 22
    ]
    
    # 类别颜色映射（用于可视化）
    CLASS_COLORS = [
        (0, 0, 0),         # 背景 - 黑色 (0-1格式)
        (1.0, 0, 0),       # animal_crab - 红色
        (0, 1.0, 0),       # animal_eel - 绿色
        (0, 0, 1.0),       # animal_etc - 蓝色
        (1.0, 1.0, 0),     # animal_fish - 黄色
        (1.0, 0, 1.0),     # animal_shells - 紫色
        (0, 1.0, 1.0),     # animal_starfish - 青色
        (0.5, 0, 0),       # plant - 深红
        (0, 0.5, 0),       # rov - 深绿
        (0, 0, 0.5),       # trash_bag - 深蓝
        (0.5, 0.5, 0),     # trash_bottle - 橄榄
        (0.5, 0, 0.5),     # trash_branch - 深紫
        (0, 0.5, 0.5),     # trash_can - 深青
        (0.5, 0.5, 0.5),   # trash_clothing - 灰色
        (0.25, 0, 0),      # trash_container - 棕红
        (0, 0.25, 0),      # trash_cup - 深绿
        (0, 0, 0.25),      # trash_net - 深蓝
        (0.25, 0.25, 0),   # trash_pipe - 深黄
        (0.25, 0, 0.25),   # trash_rope - 深紫
        (0, 0.25, 0.25),   # trash_snack_wrapper - 深青
        (0.75, 0.75, 0.75), # trash_tarp - 银灰
        (0.25, 0.25, 0.25), # trash_unknown_instance - 深灰
        (0.5, 0.25, 0)     # trash_wreckage - 棕色
    ]
    
    @classmethod
    def print_config(cls):
        """打印配置信息"""
        print("=" * 50)
        print("TrashCan检测项目配置")
        print("=" * 50)
        print(f"数据目录: {cls.DATA_DIR}")
        print(f"训练图片: {cls.TRAIN_IMG_DIR}")
        print(f"验证图片: {cls.VAL_IMG_DIR}")
        print(f"设备: {cls.DEVICE}")
        print(f"批量大小: {cls.BATCH_SIZE}")
        print(f"训练轮数: {cls.NUM_EPOCHS}")
        print(f"学习率: {cls.LEARNING_RATE}")
        print(f"类别数量: {cls.NUM_CLASSES}")
        print(f"类别名称: {cls.CLASS_NAMES}")
        print("=" * 50)

    @classmethod
    def print_enhancement_config(cls):
        """打印增强相关配置"""
        print("=" * 50)
        print("增强器配置")
        print("=" * 50)
        print(f"增强算法: {cls.ENHANCEMENT_METHOD}")
        print(f"增强损失权重: {cls.ENHANCEMENT_LOSS_WEIGHT}")
        print(f"使用简易增强头: {cls.USE_SIMPLE_ENHANCEMENT_HEAD}")
        print(f"开始阶段冻结增强头: {cls.FREEZE_ENHANCEMENT_AT_START}")
        print(f"检测专用训练轮数: {cls.DETECTOR_ONLY_EPOCHS}")
        print(f"增强头学习率倍数: {cls.ENHANCEMENT_LR_MULTIPLIER}")
        
        if cls.ENHANCEMENT_METHOD == 'clahe':
            print(f"CLAHE参数 - clip_limit: {cls.CLAHE_CLIP_LIMIT}, grid_size: {cls.CLAHE_GRID_SIZE}")
        elif cls.ENHANCEMENT_METHOD == 'white_balance':
            print(f"白平衡色温: {cls.WHITE_BALANCE_TEMPERATURE}")
        print("=" * 50)

    @classmethod
    def print_model_paths(cls):
        """打印模型保存路径"""
        print("模型保存路径:")
        print(f"  单任务模型: {cls.MODEL_SAVE_PATH}")
        print(f"  单任务最佳模型: {cls.BEST_MODEL_PATH}")
        print(f"  多任务模型: {cls.MULTI_TASK_MODEL_SAVE_PATH}")
        print(f"  多任务最佳模型: {cls.MULTI_TASK_BEST_MODEL_PATH}")
        print(f"  增强头权重: {cls.ENHANCEMENT_HEAD_SAVE_PATH}")
    
    @classmethod
    def print_all_config(cls):
        """打印所有配置"""
        cls.print_config()
        cls.print_enhancement_config()
        cls.print_model_paths()

    