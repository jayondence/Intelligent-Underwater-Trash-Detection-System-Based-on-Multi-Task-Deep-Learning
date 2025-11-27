# training.py
from utils.config_loader import get_config
from utils.logger import setup_logging, get_logger
import torch

def create_optimizer_improved(model, training_config):
    """
    创建优化器的改进版本 - 支持渐进解冻和差异化学习率
    """
    optim_config = training_config.get('optimizer', {})
    base_lr = float(optim_config.get('lr', 0.001))
    
    logger = get_logger(__name__)
    
    # ==================== 1. 渐进解冻策略 ====================
    freeze_config = training_config.get('freeze_strategy', {})
    freeze_enabled = freeze_config.get('enabled', False)
    
    if freeze_enabled:
        logger.info("渐进解冻策略已启用")
        # 获取当前阶段的冻结配置（在训练循环中动态管理）
        current_stage = training_config.get('current_training_stage', 0)
        stages = freeze_config.get('stages', [])
        if current_stage < len(stages):
            stage_config = stages[current_stage]
            freeze_modules = stage_config.get('freeze_modules', [])
            _apply_freeze_strategy(model, freeze_modules)
            logger.info(f"应用冻结策略阶段 {current_stage}: {freeze_modules}")
    
    # ==================== 2. 差异化学习率策略 ====================
    lr_config = training_config.get('differential_learning_rate', {})
    lr_enabled = lr_config.get('enabled', False)
    
    if lr_enabled:
        logger.info("差异化学习率策略已启用")
        param_groups = _create_differential_param_groups(
            model, lr_config, base_lr
        )
    else:
        # 传统方式：所有可训练参数使用相同学习率
        param_groups = [{'params': model.parameters()}]
    
    # ==================== 3. 创建优化器 ====================
    optim_type = optim_config.get('type', 'Adam').lower()
    
    if optim_type == 'Adam':
        optimizer = torch.optim.Adam(
            param_groups, 
            lr=base_lr,
            weight_decay=float(optim_config.get('weight_decay', 0))
        )
    elif optim_type == 'SGD':
        optimizer = torch.optim.SGD(
            param_groups,
            lr=base_lr,
            momentum=float(optim_config.get('momentum', 0.9)),
            weight_decay=float(optim_config.get('weight_decay', 0))
        )
    else:
        optimizer = torch.optim.Adam(param_groups, lr=base_lr)
    
    # 记录优化器配置
    _log_optimizer_config(optimizer, freeze_enabled, lr_enabled, logger)
    
    return optimizer

def _apply_freeze_strategy(model, freeze_modules):
    """
    根据配置冻结指定模块
    """
    module_mapping = {
        'enhancer': model.enhancer,
        'feature_adapter': model.feature_adapter,
        'backbone': model.backbone,
        'detector_adapter': model.detector_adapter,
        'detector_head': model.detector_head
    }
    
    for module_name in freeze_modules:
        if module_name in module_mapping:
            module = module_mapping[module_name]
            for param in module.parameters():
                param.requires_grad = False
            print(f"✅ 冻结模块: {module_name}")

def _create_differential_param_groups(model, lr_config, base_lr):
    """
    创建差异化学习率的参数组
    """
    param_groups = []
    multipliers = lr_config.get('multipliers', {})
    
    # 各模块学习率乘子配置
    lr_multipliers = {
        'backbone': multipliers.get('backbone', 0.1),
        'detector_head': multipliers.get('detector_head', 1.0),
        'detector_adapter': multipliers.get('detector_adapter', 1.0),
        'enhancer': multipliers.get('enhancer', 0.01),
        'feature_adapter': multipliers.get('feature_adapter', 0.1),
    }
    
    # 1. 编码器参数组
    backbone_params = []
    for name, param in model.backbone.named_parameters():
        if param.requires_grad:
            backbone_params.append(param)
    if backbone_params:
        param_groups.append({
            'params': backbone_params,
            'lr': base_lr * lr_multipliers['backbone'],
            'name': 'backbone'
        })
    
    # 2. 检测头参数组
    detector_head_params = []
    for param in model.detector_head.parameters():
        if param.requires_grad:
            detector_head_params.append(param)
    if detector_head_params:
        param_groups.append({
            'params': detector_head_params,
            'lr': base_lr * lr_multipliers['detector_head'],
            'name': 'detector_head'
        })
    
    # 3. 检测适配器参数组
    detector_adapter_params = []
    for param in model.detector_adapter.parameters():
        if param.requires_grad:
            detector_adapter_params.append(param)
    if detector_adapter_params:
        param_groups.append({
            'params': detector_adapter_params,
            'lr': base_lr * lr_multipliers['detector_adapter'],
            'name': 'detector_adapter'
        })
    
    # 4. 增强头参数组
    enhancer_params = []
    for param in model.enhancer.parameters():
        if param.requires_grad:
            enhancer_params.append(param)
    if enhancer_params:
        param_groups.append({
            'params': enhancer_params,
            'lr': base_lr * lr_multipliers['enhancer'],
            'name': 'enhancer'
        })
    
    # 5. 特征融合适配器参数组
    feature_adapter_params = []
    for param in model.feature_adapter.parameters():
        if param.requires_grad:
            feature_adapter_params.append(param)
    if feature_adapter_params:
        param_groups.append({
            'params': feature_adapter_params,
            'lr': base_lr * lr_multipliers['feature_adapter'],
            'name': 'feature_adapter'
        })
    
    return param_groups

def _apply_freeze_strategy(model, freeze_stages):
    """
    应用模块冻结策略
    """
    for stage in freeze_stages:
        if stage == 'enhancer':
            # 冻结增强头及其适配器
            for param in model.enhancer.parameters():
                param.requires_grad = False
            for param in model.feature_adapter.parameters():
                param.requires_grad = False
            print("✅ 冻结增强头及适配器")
            
        elif stage == 'backbone_low':
            # 冻结编码器浅层 (layer1, layer2)
            for param in model.backbone.layer1.parameters():
                param.requires_grad = False
            for param in model.backbone.layer2.parameters():
                param.requires_grad = False
            print("✅ 冻结编码器浅层 (layer1, layer2)")
            
        elif stage == 'backbone_high':
            # 冻结编码器深层 (layer3, layer4)
            for param in model.backbone.layer3.parameters():
                param.requires_grad = False
            for param in model.backbone.layer4.parameters():
                param.requires_grad = False
            print("✅ 冻结编码器深层 (layer3, layer4)")
            
        elif stage == 'detector_adapter':
            # 冻结检测适配器
            for param in model.detector_adapter.parameters():
                param.requires_grad = False
            print("✅ 冻结检测适配器")

def _create_differential_param_groups(model, lr_config, base_lr):
    """
    创建差异化学习率的参数组
    """
    param_groups = []
    
    # 各模块学习率乘子
    lr_multipliers = {
        'backbone': lr_config.get('backbone_multiplier', 0.1),
        'detector_head': lr_config.get('detector_head_multiplier', 1.0),
        'detector_adapter': lr_config.get('detector_adapter_multiplier', 1.0),
        'enhancer': lr_config.get('enhancer_multiplier', 0.01),
        'feature_adapter': lr_config.get('feature_adapter_multiplier', 0.1),
    }
    
    # 1. 编码器参数组
    backbone_params = []
    for name, param in model.backbone.named_parameters():
        if param.requires_grad:
            backbone_params.append(param)
    if backbone_params:
        param_groups.append({
            'params': backbone_params,
            'lr': base_lr * lr_multipliers['backbone'],
            'name': 'backbone'
        })
    
    # 2. 检测头参数组
    detector_head_params = []
    for param in model.detector_head.parameters():
        if param.requires_grad:
            detector_head_params.append(param)
    if detector_head_params:
        param_groups.append({
            'params': detector_head_params,
            'lr': base_lr * lr_multipliers['detector_head'],
            'name': 'detector_head'
        })
    
    # 3. 检测适配器参数组
    detector_adapter_params = []
    for param in model.detector_adapter.parameters():
        if param.requires_grad:
            detector_adapter_params.append(param)
    if detector_adapter_params:
        param_groups.append({
            'params': detector_adapter_params,
            'lr': base_lr * lr_multipliers['detector_adapter'],
            'name': 'detector_adapter'
        })
    
    # 4. 增强头参数组
    enhancer_params = []
    for param in model.enhancer.parameters():
        if param.requires_grad:
            enhancer_params.append(param)
    if enhancer_params:
        param_groups.append({
            'params': enhancer_params,
            'lr': base_lr * lr_multipliers['enhancer'],
            'name': 'enhancer'
        })
    
    # 5. 特征融合适配器参数组
    feature_adapter_params = []
    for param in model.feature_adapter.parameters():
        if param.requires_grad:
            feature_adapter_params.append(param)
    if feature_adapter_params:
        param_groups.append({
            'params': feature_adapter_params,
            'lr': base_lr * lr_multipliers['feature_adapter'],
            'name': 'feature_adapter'
        })
    
    return param_groups

def _log_optimizer_config(optimizer, freeze_enabled, lr_enabled, logger):
    """
    记录优化器配置信息
    """
    logger.info(f"优化器类型: {type(optimizer).__name__}")
    logger.info(f"模块冻结: {'启用' if freeze_enabled else '禁用'}")
    logger.info(f"差异化学习率: {'启用' if lr_enabled else '禁用'}")
    
    if lr_enabled:
        for i, group in enumerate(optimizer.param_groups):
            name = group.get('name', f'group_{i}')
            lr = group['lr']
            num_params = sum(p.numel() for p in group['params'])
            logger.info(f"  - {name}: LR={lr:.2e}, 参数数={num_params:,}")

def unfreeze_modules(model, modules_to_unfreeze):
    """
    在训练过程中解冻指定模块
    """
    for module_name in modules_to_unfreeze:
        if module_name == 'enhancer':
            for param in model.enhancer.parameters():
                param.requires_grad = True
            for param in model.feature_adapter.parameters():
                param.requires_grad = True
            print("✅ 解冻增强头及适配器")
            
        elif module_name == 'backbone':
            for param in model.backbone.parameters():
                param.requires_grad = True
            print("✅ 解冻编码器")
            
        elif module_name == 'detector_adapter':
            for param in model.detector_adapter.parameters():
                param.requires_grad = True
            print("✅ 解冻检测适配器")


def setup_training_phases(training_config):
    """设置训练阶段管理"""
    freeze_config = training_config.get('freeze_strategy', {})
    if not freeze_config.get('enabled', False):
        return None
    
    stages = freeze_config.get('stages', [])
    current_stage = 0
    stage_start_epoch = 1
    
    return {
        'stages': stages,
        'current_stage': current_stage,
        'stage_start_epoch': stage_start_epoch,
        'total_epochs': training_config.get('epochs', 50)
    }

def create_scheduler_improved(optimizer, training_config):
    """
    创建学习率调度器 - 新增功能
    """
    logger = get_logger(__name__)
    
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