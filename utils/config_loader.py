# utils/config.py - 增强版本，支持配置合并
"""增强的配置管理系统 - 支持现有配置合并"""
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import copy

class ConfigManager:
    """配置管理器 - 支持多配置源合并"""
    
    def __init__(self):
        self.config = {}
        self.exp_dir = None
        self.original_configs = {}  # 保存原始配置
    
    def load_and_merge_configs(self, experiment_config_path: str = None, 
                             individual_configs: Dict[str, str] = None) -> Dict[str, Any]:
        """加载并合并配置（支持实验配置和独立配置）"""
        
        if experiment_config_path and Path(experiment_config_path).exists():
            # 方式1: 使用统一的实验配置
            self.config = self._load_experiment_config(experiment_config_path)
        elif individual_configs:
            # 方式2: 合并独立的配置文件（向后兼容）
            self.config = self._merge_individual_configs(individual_configs)
        
        # 设置实验信息
        self._setup_experiment_info()
        
        # 验证和修复配置一致性
        self._validate_and_fix_config()
        
        return self.config
    
    def _load_experiment_config(self, config_path: str) -> Dict[str, Any]:
        """加载实验配置文件"""
        config = load_config(config_path)
        self.original_configs['experiment'] = copy.deepcopy(config)
        print(f"Loaded experiment config: {config_path}")
        return config
    
    def _setup_experiment_info(self):
        """设置实验信息"""
        experiment_info = self.config.setdefault('experiment', {})
        experiment_info.setdefault('name', 'underwater_detection')
        experiment_info.setdefault('version', 'v1.0')
        experiment_info.setdefault('created', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    def _validate_and_fix_config(self):
        """验证和修复配置一致性"""
        # 统一 input_size
        dataset_size = self.config.get('dataset', {}).get('input_size')
        training_size = self.config.get('training', {}).get('input_size')
        
        if dataset_size and training_size and dataset_size != training_size:
            print(f"Input size mismatch: dataset={dataset_size}, training={training_size}")
            # 使用 dataset 的 input_size
            self.config['training']['input_size'] = dataset_size
            print(f"Unified input size to: {dataset_size}")
        
        # 确保类别数量正确
        classes = self.config.get('dataset', {}).get('classes', [])
        if classes:
            actual_num_classes = len(classes)
            model_num_classes = self.config.get('model', {}).get('num_classes')
            if model_num_classes and model_num_classes != actual_num_classes:
                print(f"Class number mismatch: model={model_num_classes}, actual={actual_num_classes}")
                self.config['model']['num_classes'] = actual_num_classes
                print(f"Updated model num_classes to: {actual_num_classes}")

    def setup_experiment_directory(self) -> Path:
        """设置实验目录结构"""
        exp_name = self.config['experiment']['name']
        version = self.config['experiment']['version']
        
        self.exp_dir = Path('experiments') / exp_name / version
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建子目录
        (self.exp_dir / 'checkpoints').mkdir(exist_ok=True)
        (self.exp_dir / 'logs').mkdir(exist_ok=True)
        (self.exp_dir / 'visualizations').mkdir(exist_ok=True)
        (self.exp_dir / 'configs').mkdir(exist_ok=True)
        
        # 保存当前配置和原始配置
        self.save_current_config()
        
        print(f"Experiment directory: {self.exp_dir}")
        return self.exp_dir
    
    def save_current_config(self):
        """保存当前配置到实验目录"""
        if self.exp_dir:
            # 保存统一配置
            config_path = self.exp_dir / 'configs' / 'experiment_config.yaml'
            save_config(self.config, config_path)
            
            # 保存原始配置（用于复现）
            for config_name, original_config in self.original_configs.items():
                original_path = self.exp_dir / 'configs' / f'original_{config_name}.yaml'
                save_config(original_config, original_path)
    
    def get_model_config(self) -> Dict[str, Any]:
        """获取模型相关配置"""
        return self.config.get('model', {})
    
    def get_training_config(self) -> Dict[str, Any]:
        """获取训练相关配置"""
        return self.config.get('training', {})
    
    def get_dataset_config(self) -> Dict[str, Any]:
        """获取数据集相关配置"""
        return self.config.get('dataset', {})
    
    def get_evaluation_config(self) -> Dict[str, Any]:
        """获取评估相关配置"""
        return self.config.get('evaluation', {})

# 保持向后兼容的函数
def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config

def save_config(config: Dict[str, Any], save_path: str):
    """保存配置到文件"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

def setup_experiment(config: Dict[str, Any]) -> Path:
    """向后兼容的函数"""
    manager = ConfigManager()
    manager.config = config
    return manager.setup_experiment_directory()


def load_all_configs(experiment_config_path: str = None, create_exp_dir: bool = False, **kwargs):  # 🎯 添加 create_exp_dir 参数
    """
    加载完整配置系统 - 独立版本
    """
    # 延迟导入以避免循环依赖
    from utils.config_loader import ConfigManager
    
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