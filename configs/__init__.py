# configs/__init__.py - 简化版本
"""配置管理包"""
from .config_loader import load_all_configs, create_config_from_existing, get_config

__all__ = ['load_all_configs', 'create_config_from_existing', 'get_config']