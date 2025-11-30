# configs/config_loader.py
"""独立的配置加载器 - 不依赖其他模块"""
import yaml
from pathlib import Path
from typing import Dict, Any

def load_all_configs(experiment_config_path: str = None, create_exp_dir: bool = False, **kwargs):  # 🎯 添加 create_exp_dir 参数
    """
    加载完整配置系统 - 独立版本
    """
    # 延迟导入以避免循环依赖
    from utils1.config import ConfigManager
    
    manager = ConfigManager()
    
    if experiment_config_path and Path(experiment_config_path).exists():
        config = manager.load_and_merge_configs(
            experiment_config_path=experiment_config_path
        )
    elif kwargs:
        config = manager.load_and_merge_configs(individual_configs=kwargs)
    else:
        default_configs = {
            'data': 'configs/data.yaml',
            'model': 'configs/model.yaml', 
            'train': 'configs/train.yaml',
            'detect_eval': 'configs/detect_eval.yaml'
        }
        # 只使用存在的配置文件
        existing_configs = {}
        for name, path in default_configs.items():
            if Path(path).exists():
                existing_configs[name] = path
        config = manager.load_and_merge_configs(individual_configs=existing_configs)
    
    # 🎯 只有在明确要求时才创建实验目录
    exp_dir = None
    if create_exp_dir:
        exp_dir = manager.setup_experiment_directory()
    
    return {
        'manager': manager,
        'experiment': config,
        'model': manager.get_model_config(),
        'training': manager.get_training_config(), 
        'dataset': manager.get_dataset_config(),
        'evaluation': manager.get_evaluation_config(),
        'exp_dir': exp_dir  # 可能为None
    }

def create_config_from_existing(create_exp_dir: bool = False):  # 🎯 添加参数
    """基于现有配置文件创建实验配置"""
    return load_all_configs(create_exp_dir=create_exp_dir)

def get_config(use_experiment_config: bool = False, create_exp_dir: bool = False):  # 🎯 添加参数
    """获取当前配置"""
    if use_experiment_config and Path('configs/experiment.yaml').exists():
        return load_all_configs(experiment_config_path='configs/experiment.yaml', create_exp_dir=create_exp_dir)
    else:
        return load_all_configs(create_exp_dir=create_exp_dir)