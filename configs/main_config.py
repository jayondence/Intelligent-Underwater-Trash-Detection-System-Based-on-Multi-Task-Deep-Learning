class MainConfig:
    """主demo配置文件 - 用于控制main.py的输入参数"""
    
    # ========== 选择要运行的脚本 ==========
    # 可选: 'pretrain_enhancement', 'fasterrcnn', 'multitask_model'
    SCRIPT_TO_RUN = 'multitask_model'
    
    # ========== 各脚本的参数配置 ==========
    
    # 1. 预训练增强头脚本参数（run_pretrain_enhancement.py）
    PRETRAIN_ENHANCEMENT_PARAMS = {
        'mode': 'evaluate',  # 运行模式: 'pretrain'(训练), 'evaluate'(评估), 'inference'(推理)
        'weights_path': 'checkpoints/enhancement_head_pretrained_best.pth',  # 模型权重路径（完整模型或仅增强头），评估和推理模式必须指定
        'num_samples': 5,  # 评估模式下，验证集采样的图像数量
        'single_image_path': None,  # 单张图像评估路径，用于无参考评估
        'output_path': 'results/enhancement_pretrain',  # 输出目录/文件路径(评估和推理模式共用但自动分区)
        'input_path': 'test',  # 推理模式下输入图像/文件夹路径
        'resize_output': None,  # 输出图像尺寸，格式"高度,宽度"，如"480,640"
        'image_extensions': 'jpg,jpeg,png,bmp',  # 文件夹推理时支持的图像扩展名（逗号分隔）
        'test_only': False  # 仅测试模型加载，不进行实际处理
    }
    
    # 2. FasterRCNN脚本参数（run_fasterrcnn.py）
    FASTER_RCNN_PARAMS = {
        # 通用参数
        'mode': 'evaluate',  # 运行模式: 'train'(训练), 'evaluate'(评估), 'inference'(推理)
        'model_path': 'checkpoints/faster_rcnn_trashcan_best.pth',  # 模型权重路径
        
        # 评估模式专用参数
        'save_path': 'results/fasterrcnn/evaluate',  # 评估结果保存目录
        
        # 推理模式专用参数
        'image_path': None,  # 单张图像推理路径（推理模式）
        'folder_path': 'test',  # 批量图像推理的文件夹路径（推理模式）
        'threshold': 0.5,  # 检测置信度阈值（推理和评估模式）
        'save': True,  # 是否保存推理结果（推理模式）
        'output_dir': 'results/fasterrcnn/inference'  # 结果保存目录（推理模式）
    }
    
    # 3. 多任务模型脚本参数（run_multitask_model.py）
    MULTITASK_MODEL_PARAMS = {
        # 通用参数
        'action': 'inference',  # 运行模式: 'train'(训练), 'evaluate'(评估), 'inference'(推理)
        'model': 'checkpoints/multi_task_faster_rcnn_best.pth',  # 多任务模型权重路径
        
        # 训练模式专用参数
        'debug': False,  # 是否启用调试模式（使用微型数据集）
        'epochs': None,  # 训练轮数，None则使用config默认值
        'batch_size': None,  # 批量大小，None则使用config默认值
        'pretrained_enhancement': 'checkpoints/enhancement_head_pretrained_best.pth',  # 预训练增强头权重路径
        'simple': False,  # 是否使用简易增强头结构
        
        # 评估模式专用参数
        'save_dir': 'results/multitask_model/evaluate',  # 评估结果保存目录
        
        # 推理模式专用参数
        'image': None,  # 单张图像推理路径（推理模式）
        'folder': 'test',  # 批量图像推理的文件夹路径（推理模式）
        'mode': 'both',  # 推理模式: 'detection_only'(仅检测), 'enhancement_only'(仅增强), 'both'(检测+增强)
        'threshold': 0.5,  # 检测置信度阈值（推理模式）
        'save': True,  # 是否保存推理结果（推理模式）
        'show': False,  # 是否显示推理结果（推理模式）
        'output_path': 'results/multitask_model/inference'  # 结果保存目录（推理模式）
    }
    
    @classmethod
    def get_params(cls, script_name):
        """获取指定脚本的参数"""
        if script_name == 'pretrain_enhancement':
            return cls.PRETRAIN_ENHANCEMENT_PARAMS
        elif script_name == 'fasterrcnn':
            return cls.FASTER_RCNN_PARAMS
        elif script_name == 'multitask_model':
            return cls.MULTITASK_MODEL_PARAMS
        else:
            raise ValueError(f"未知的脚本名称: {script_name}")
    
    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("=" * 50)
        print(f"主配置 - 当前选择运行: {cls.SCRIPT_TO_RUN}")
        print("=" * 50)
        
        params = cls.get_params(cls.SCRIPT_TO_RUN)
        print(f"脚本参数:")
        for key, value in params.items():
            print(f"  {key}: {value}")
        print("=" * 50)