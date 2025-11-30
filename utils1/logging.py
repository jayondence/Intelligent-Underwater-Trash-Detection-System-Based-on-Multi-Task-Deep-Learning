# utils/logging.py
"""基础日志工具 - Phase 1 简化版本"""
import logging
import sys
from pathlib import Path
from datetime import datetime

def setup_logging(exp_dir: Path = None, level=logging.INFO):
    """基础日志设置
    
    Args:
        exp_dir: 实验目录，日志文件将保存在此目录下（不再使用logs子目录）
        level: 日志级别
    """
    logger = logging.getLogger()
    logger.setLevel(level)
    
    # 清除已有的处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # 控制台处理器 - 🎯 确保始终有控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # 格式化
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 🎯 添加name字段
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # 如果提供了实验目录，添加文件处理器（直接放在实验目录下）
    if exp_dir:
        exp_dir.mkdir(parents=True, exist_ok=True)  # 🎯 确保目录存在
        log_file = exp_dir / f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info(f"日志文件: {log_file}")  # 🎯 使用logger记录
    
    logger.info("日志系统初始化完成")
    return logger

def get_logger(name: str):
    """获取logger - 🎯 确保logger有处理器"""
    logger = logging.getLogger(name)
    
    # 如果logger没有处理器，添加一个默认的控制台处理器
    if not logger.handlers and not logging.getLogger().handlers:
        # 根logger也没有处理器，需要先初始化
        setup_logging()
    
    return logger