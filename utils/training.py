# utils/training.py
"""训练相关工具函数 - 新增文件"""
import torch
import numpy as np
from typing import Dict, Any, List
from .logging import get_logger

logger = get_logger(__name__)

def setup_training_environment(config: Dict[str, Any]):
    """设置训练环境"""
    # 设置随机种子
    seed = config.get('training', {}).get('seed', 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # 设备设置
    device_config = config.get('training', {}).get('device', 'auto')
    if device_config == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_config)
    
    logger.info(f"训练环境: 设备={device}, 随机种子={seed}")
    return device

def calculate_learning_rate(optimizer):
    """计算当前学习率"""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0

def check_gradients(model, logger=None):
    """检查梯度状态"""
    if logger is None:
        logger = get_logger(__name__)
    
    total_norm = 0.0
    has_nan = False
    num_params = 0
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            num_params += 1
            
            if torch.isnan(param.grad).any():
                has_nan = True
                logger.warning(f"梯度包含NaN: {name}")
    
    if num_params > 0:
        total_norm = total_norm ** 0.5
        logger.info(f"梯度范数: {total_norm:.6f}, 参数数量: {num_params}")
    
    return total_norm, has_nan