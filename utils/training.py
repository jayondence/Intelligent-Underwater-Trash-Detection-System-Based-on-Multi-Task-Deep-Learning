from utils.logging import get_logger
import torch
import torch.nn as nn

def unwrap_model(model):

    m = model
    # 先剥 DataParallel/DDP
    if isinstance(m, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        m = m.module
    # 继续剥常见外壳
        changed = True
        while changed:
            changed = False
            for attr in ("model", "module", "net"):
                if hasattr(m, attr) and isinstance(getattr(m, attr), nn.Module):
                    m = getattr(m, attr)
                    changed = True
                    return m

def _resolve_attr(root, dotted_name):

    obj = root
    for part in dotted_name.split('.'):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
        return obj

def _log_module_trainables(model, logger):
    """打印常用子模块的可训练参数数量，便于调试"""
    for name in ['backbone', 'neck', 'det_head', 'enhancer']:
        mod = getattr(model, name, None)
        if isinstance(mod, nn.Module):
            n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
            logger.info(f"Trainable params in {name}: {n}")

def _collect_trainable_params(model: nn.Module, train_modules=None):
    """
    收集可训练参数：
    1) 若 train_modules 指定，逐项解析并收集其中 requires_grad=True 的参数（去重）
    2) 若 1) 为空，回退到全模型 requires_grad=True 的参数
    3) 若 2) 仍为空，最终兜底：使用全模型参数（忽略 requires_grad）并打印严重警告
    """
    logger = get_logger(__name__)
    root = unwrap_model(model)

    # 调试输出
    _log_module_trainables(root, logger)

    # 1) 指定模块收集
    if train_modules:
        collected, seen = [], set()
        for name in train_modules:
            mod = _resolve_attr(root, name)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    if p.requires_grad and id(p) not in seen:
                        collected.append(p)
                        seen.add(id(p))
            else:
                logger.warning(f"train_modules 中的项未找到或不是 nn.Module: {name}")

        if len(collected) > 0:
            logger.info(f"按 train_modules 收集到可训练参数: {sum(p.numel() for p in collected)}")
            return collected

        logger.warning("train_modules 未匹配到任何可训练参数，回退到全模型可训练参数")

    # 2) 全模型 requires_grad=True
    params = [p for p in root.parameters() if p.requires_grad]
    if len(params) > 0:
        logger.info(f"收集到可训练参数: {sum(p.numel() for p in params)}")
        return params

    # 3) 最终兜底（避免空列表直接报错，便于继续定位）
    logger.error("未找到任何 requires_grad=True 的参数。将暂时收集全模型参数以避免崩溃，请检查冻结/配置。")
    params = list(root.parameters())
    logger.info(f"兜底收集到参数: {sum(p.numel() for p in params)}（注意：其中部分参数可能本不应训练）")
    return params
def create_optimizer_improved(model, training_config):
    """
    创建优化器（改进版）
    支持：
    - training.optimizer.type: 'adam' | 'adamw' | 'sgd'
    - training.optimizer.lr / weight_decay / momentum / nesterov
    - training.train_modules: ['neck','det_head','enhancer']（可选）
    """
    logger = get_logger(__name__)
    optim_config = training_config.get('optimizer', {})
    optim_type = str(optim_config.get('type', 'Adam')).lower()
    lr = float(optim_config.get('lr', 1e-3))
    weight_decay = float(optim_config.get('weight_decay', 0.0))
    momentum = float(optim_config.get('momentum', 0.9))
    nesterov = bool(optim_config.get('nesterov', True))

    
    train_modules = training_config.get('train_modules', None)
    logger.info(f"train_modules from config: {train_modules}")

    params = _collect_trainable_params(model, train_modules)

    if optim_type == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif optim_type == 'sgd':
        optimizer = torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov)
    else:
        # 默认 Adam
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    logger.info(f"创建优化器 - 类型: {optim_type}, 学习率: {lr}, weight_decay: {weight_decay}")
    return optimizer
def create_scheduler_improved(optimizer, training_config):
    """
    创建学习率调度器（改进版）
    支持：
    - training.scheduler.enabled: bool
    - training.scheduler.type: 'StepLR' | 'ReduceLROnPlateau'
    """
    logger = get_logger(__name__)
    scheduler_config = training_config.get('scheduler', {})
    enabled = bool(scheduler_config.get('enabled', False))
    if not enabled:
        logger.info("学习率调度器未启用")
        return None


    scheduler_type = str(scheduler_config.get('type', 'StepLR')).lower()

    if scheduler_type == 'steplr':
        step_size = int(scheduler_config.get('step_size', 10))
        gamma = float(scheduler_config.get('gamma', 0.1))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        logger.info(f"创建 StepLR 调度器 - step_size: {step_size}, gamma: {gamma}")

    elif scheduler_type == 'reducelronplateau':
        factor = float(scheduler_config.get('factor', 0.1))
        patience = int(scheduler_config.get('patience', 10))
        mode = str(scheduler_config.get('mode', 'min'))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=mode, factor=factor, patience=patience, verbose=True
        )
        logger.info(f"创建 ReduceLROnPlateau 调度器 - factor: {factor}, patience: {patience}, mode: {mode}")

    else:
        logger.warning(f"未知调度器类型: {scheduler_type}, 使用默认 StepLR(step=10, gamma=0.1)")
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    return scheduler