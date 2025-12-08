# 创建一个新的文件 model_utils.py 或直接在 model.py 中添加

import torch
import os
from config import Config


def save_multi_task_model(model, optimizer, epoch, total_loss, detection_loss, 
                         enhancement_loss, mAP=None, is_best=False, is_latest=False):
    """
    保存多任务模型检查点
    
    Args:
        model: 多任务模型
        optimizer: 优化器
        epoch: 当前轮数
        total_loss: 总损失
        detection_loss: 检测损失
        enhancement_loss: 增强损失
        mAP: 当前mAP分数
        is_best: 是否是最佳模型
        is_latest: 是否保存为最新模型
    """
    # 创建检查点数据
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'total_loss': total_loss,
        'detection_loss': detection_loss,
        'enhancement_loss': enhancement_loss,
        'mAP': mAP,
        'config': {
            'num_classes': Config.NUM_CLASSES,
            'class_names': Config.CLASS_NAMES,
            'enhancement_method': Config.ENHANCEMENT_METHOD,
            'enhancement_loss_weight': Config.ENHANCEMENT_LOSS_WEIGHT,
            'use_simple_enhancement_head': Config.USE_SIMPLE_ENHANCEMENT_HEAD,
            'freeze_enhancement_at_start': Config.FREEZE_ENHANCEMENT_AT_START,
        }
    }
    
    # 保存常规检查点
    torch.save(checkpoint, Config.MULTI_TASK_MODEL_SAVE_PATH)
    print(f"多任务模型检查点已保存到: {Config.MULTI_TASK_MODEL_SAVE_PATH}")
    
    # 如果是最佳模型，额外保存
    if is_best:
        torch.save(checkpoint, Config.MULTI_TASK_BEST_MODEL_PATH)
        print(f"🎉 最佳多任务模型已保存到: {Config.MULTI_TASK_BEST_MODEL_PATH}")
        
        # 如果配置要求，单独保存增强头权重
        if Config.SAVE_ENHANCEMENT_HEAD_ONLY and hasattr(model, 'enhancement_head'):
            enhancement_head_state = {
                'enhancement_head_state_dict': model.enhancement_head.state_dict(),
                'epoch': epoch,
                'enhancement_loss': enhancement_loss,
                'config': checkpoint['config']
            }
            torch.save(enhancement_head_state, Config.ENHANCEMENT_HEAD_BEST_PATH)
            print(f"  最佳增强头权重已保存到: {Config.ENHANCEMENT_HEAD_BEST_PATH}")
    
    # 如果是最新模型，额外保存
    if is_latest:
        torch.save(checkpoint, Config.MULTI_TASK_LATEST_MODEL_PATH)
        print(f"最新多任务模型已保存到: {Config.MULTI_TASK_LATEST_MODEL_PATH}")


def load_multi_task_model(model_path, model=None, optimizer=None, device=None):
    """
    加载多任务模型检查点
    
    Args:
        model_path: 模型文件路径
        model: 模型实例（如果为None则只返回检查点）
        optimizer: 优化器实例（可选）
        device: 设备
    
    Returns:
        加载的模型和优化器（如果提供了的话），或者检查点字典
    """
    if device is None:
        device = Config.DEVICE
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    print(f"从 {model_path} 加载检查点:")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  总损失: {checkpoint.get('total_loss', 'N/A'):.4f}")
    print(f"  检测损失: {checkpoint.get('detection_loss', 'N/A'):.4f}")
    print(f"  增强损失: {checkpoint.get('enhancement_loss', 'N/A'):.4f}")
    print(f"  mAP: {checkpoint.get('mAP', 'N/A'):.4f}")
    
    # 如果提供了模型，加载状态字典
    if model is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        print("  模型权重已加载")
    
    # 如果提供了优化器，加载优化器状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("  优化器状态已加载")
    
    # 返回检查点
    return checkpoint


def save_enhancement_head_only(model, epoch, enhancement_loss, is_best=False):
    """
    单独保存增强头权重
    
    Args:
        model: 多任务模型
        epoch: 当前轮数
        enhancement_loss: 增强损失
        is_best: 是否是最佳增强头
    """
    if not hasattr(model, 'enhancement_head'):
        print("警告: 模型没有增强头属性")
        return
    
    # 创建增强头检查点
    checkpoint = {
        'enhancement_head_state_dict': model.enhancement_head.state_dict(),
        'epoch': epoch,
        'enhancement_loss': enhancement_loss,
        'config': {
            'enhancement_method': Config.ENHANCEMENT_METHOD,
            'use_simple_enhancement_head': Config.USE_SIMPLE_ENHANCEMENT_HEAD,
        }
    }
    
    # 保存增强头权重
    torch.save(checkpoint, Config.ENHANCEMENT_HEAD_SAVE_PATH)
    print(f"增强头权重已保存到: {Config.ENHANCEMENT_HEAD_SAVE_PATH}")
    
    # 如果是最佳，额外保存
    if is_best:
        torch.save(checkpoint, Config.ENHANCEMENT_HEAD_BEST_PATH)
        print(f"🎉 最佳增强头权重已保存到: {Config.ENHANCEMENT_HEAD_BEST_PATH}")


def load_enhancement_head_only(model_path, model):
    """
    单独加载增强头权重
    
    Args:
        model_path: 增强头权重文件路径
        model: 多任务模型
    
    Returns:
        加载的检查点
    """
    if not hasattr(model, 'enhancement_head'):
        print("错误: 模型没有增强头属性")
        return None
    
    # 加载检查点
    checkpoint = torch.load(model_path, map_location=Config.DEVICE, weights_only=False)
    
    print(f"从 {model_path} 加载增强头权重:")
    print(f"  训练轮数: {checkpoint.get('epoch', 'N/A')}")
    print(f"  增强损失: {checkpoint.get('enhancement_loss', 'N/A'):.4f}")
    
    # 加载增强头权重
    model.enhancement_head.load_state_dict(checkpoint['enhancement_head_state_dict'])
    print("  增强头权重已加载")
    
    return checkpoint


def print_model_info(checkpoint):
    """打印模型检查点信息"""
    print("="*60)
    print("模型检查点信息")
    print("="*60)
    
    if 'epoch' in checkpoint:
        print(f"训练轮数: {checkpoint['epoch']}")
    
    if 'total_loss' in checkpoint:
        print(f"总损失: {checkpoint['total_loss']:.4f}")
    
    if 'detection_loss' in checkpoint:
        print(f"检测损失: {checkpoint['detection_loss']:.4f}")
    
    if 'enhancement_loss' in checkpoint:
        print(f"增强损失: {checkpoint['enhancement_loss']:.4f}")
    
    if 'mAP' in checkpoint:
        print(f"mAP: {checkpoint['mAP']:.4f}")
    
    if 'config' in checkpoint:
        config = checkpoint['config']
        print(f"配置信息:")
        if 'num_classes' in config:
            print(f"  类别数量: {config['num_classes']}")
        if 'enhancement_method' in config:
            print(f"  增强算法: {config['enhancement_method']}")
        if 'enhancement_loss_weight' in config:
            print(f"  增强损失权重: {config['enhancement_loss_weight']}")
    
    print("="*60)