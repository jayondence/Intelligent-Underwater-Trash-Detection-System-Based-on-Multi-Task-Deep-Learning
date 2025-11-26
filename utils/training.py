from utils.config_loader import get_config
from utils.logger import setup_logging, get_logger
import torch

def create_optimizer_improved(model, training_config):
    """
    创建优化器的改进版本 - 支持更多选项但保持兼容
    """
    optim_config = training_config.get('optimizer', {})
    optim_type = optim_config.get('type', 'Adam').lower()
    lr = float(optim_config.get('lr', 0.001))
    
    logger = get_logger(__name__)
    
    # 支持更多优化器，但默认使用原有逻辑
    if optim_type == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=lr,
            weight_decay=float(optim_config.get('weight_decay', 0))
        )
    elif optim_type == 'sgd':
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(optim_config.get('momentum', 0.9)),
            weight_decay=float(optim_config.get('weight_decay', 0))
        )
    else:
        # 回退到原有默认行为
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        logger.warning(f"未知优化器类型: {optim_type}, 使用默认Adam")
    
    logger.info(f"创建优化器 - 类型: {optim_type}, 学习率: {lr}")
    return optimizer

def create_scheduler_improved(optimizer, training_config):
    """
    创建学习率调度器 - 新增功能
    """
    logger = get_logger(__name__)  # 移到函数开头
    
    scheduler_config = training_config.get('scheduler', {})
    enabled = scheduler_config.get('enabled', False)
    
    if not enabled:
        logger.info("学习率调度器未启用")
        return None
    
    scheduler_type = scheduler_config.get('type', 'StepLR').lower()
    
    if scheduler_type == 'steplr':
        step_size = scheduler_config.get('step_size', 10)
        gamma = scheduler_config.get('gamma', 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=step_size, 
            gamma=gamma
        )
        logger.info(f"创建StepLR调度器 - step_size: {step_size}, gamma: {gamma}")
    
    elif scheduler_type == 'reducelronplateau':
        factor = scheduler_config.get('factor', 0.1)
        patience = scheduler_config.get('patience', 10)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=factor,
            patience=patience,
            verbose=True
        )
        logger.info(f"创建ReduceLROnPlateau调度器 - factor: {factor}, patience: {patience}")
    
    else:
        logger.warning(f"未知调度器类型: {scheduler_type}, 使用默认StepLR")
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    return scheduler