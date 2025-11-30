# utils/enhancer_weight_loader.py
"""
增强权重加载器 - 简洁可靠版本
专门用于加载预训练的增强模型权重到多任务架构
"""

import os
import torch
import torch.nn as nn
from typing import Dict, Tuple
import torchvision

class EnhancerWeightLoader:
    """
    增强权重加载器
    
    支持三种预训练权重格式：
    1. 增强头权重 (enhancer_only.pth)
    2. 增强头+适配器权重 (enhancer_adapter.pth)  
    3. 完整模型权重 (enhancer_full.pth)
    """
    
    def __init__(self, verbose: bool = True):
        """
        初始化加载器
        
        Args:
            verbose: 是否显示加载详情
        """
        self.verbose = verbose
    
    def load_weights(self, 
                    model: nn.Module,
                    checkpoint_path: str,
                    load_mode: str = "auto") -> Dict[str, int]:
        """
        加载增强权重到模型
        
        Args:
            model: 目标模型（多任务模型或增强模型）
            checkpoint_path: 权重文件路径
            load_mode: 加载模式 ["auto", "enhancer", "enhancer_adapter", "full"]
            
        Returns:
            各模块加载的参数数量统计
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")
        
        # 加载检查点
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if self.verbose:
            print(f"📦 加载增强权重: {checkpoint_path}")
            print(f"   文件格式: {list(checkpoint.keys())}")
        
        # 自动检测加载模式
        if load_mode == "auto":
            load_mode = self._detect_load_mode(checkpoint)
        
        # 根据模式加载权重
        if load_mode == "enhancer":
            return self._load_enhancer_only(model, checkpoint)
        elif load_mode == "enhancer_adapter":
            return self._load_enhancer_adapter(model, checkpoint)
        elif load_mode == "full":
            return self._load_full_model(model, checkpoint)
        else:
            raise ValueError(f"不支持的加载模式: {load_mode}")
    
    def _detect_load_mode(self, checkpoint: Dict) -> str:
        """自动检测权重文件格式"""
        keys = checkpoint.keys()
        
        if 'enhancer_state_dict' in keys and 'adapter_state_dict' in keys:
            return "full"
        elif 'enhancer' in keys and 'adapter' in keys:
            return "enhancer_adapter"
        elif 'enhancer_state_dict' in keys or all('enhancer' in k for k in keys if isinstance(k, str)):
            return "enhancer"
        else:
            # 默认尝试作为增强头权重加载
            return "enhancer"

    def _load_enhancer_only(self, model: nn.Module, checkpoint: Dict) -> Dict[str, int]:
        """仅加载增强头权重"""
        if self.verbose:
            print("🔧 加载模式: 仅增强头")
        
        # 获取增强头状态字典
        if 'enhancer_state_dict' in checkpoint:
            enhancer_state = checkpoint['enhancer_state_dict']
        else:
            enhancer_state = checkpoint
        
        # 加载到模型的增强头模块
        return self._load_to_module(model.enhancer, enhancer_state, "增强头")
    
    def _load_enhancer_adapter(self, model: nn.Module, checkpoint: Dict) -> Dict[str, int]:
        """加载增强头和适配器权重"""
        if self.verbose:
            print("🔧 加载模式: 增强头+适配器")
        
        results = {}
        
        # 加载增强头
        if 'enhancer' in checkpoint:
            enhancer_state = checkpoint['enhancer']
        else:
            enhancer_state = checkpoint['enhancer_state_dict']
        
        results['enhancer'] = self._load_to_module(model.enhancer, enhancer_state, "增强头")
        
        # 加载适配器 - 修复属性名
        if 'adapter' in checkpoint:
            adapter_state = checkpoint['adapter']
        else:
            adapter_state = checkpoint['adapter_state_dict']
        
        # 🎯 修复：使用 feature_adapter 而不是 adapter
        if hasattr(model, 'feature_adapter'):
            results['feature_adapter'] = self._load_to_module(
                model.feature_adapter, adapter_state, "特征融合适配器"
            )
        else:
            print("⚠️  模型中没有找到 feature_adapter 属性")
        
        return results

    def _load_full_model(self, model: nn.Module, checkpoint: Dict) -> Dict[str, int]:
        """加载完整模型权重（编码器+适配器+增强头）"""
        if self.verbose:
            print("🔧 加载模式: 完整模型")
        
        results = {}
        
        # 加载编码器（如果存在且需要）
        if hasattr(model, 'backbone') and 'encoder_state_dict' in checkpoint:
            results['encoder'] = self._load_to_module(
                model.backbone, checkpoint['encoder_state_dict'], "编码器"
            )
        
        # 加载适配器 - 修复属性名
        if hasattr(model, 'feature_adapter'):
            results['feature_adapter'] = self._load_to_module(
                model.feature_adapter, checkpoint['adapter_state_dict'], "特征融合适配器"
            )
        else:
            print("⚠️  模型中没有找到 feature_adapter 属性")
        
        # 加载增强头
        if hasattr(model, 'enhancer'):
            results['enhancer'] = self._load_to_module(
                model.enhancer, checkpoint['enhancer_state_dict'], "增强头"
            )
        else:
            print("⚠️  模型中没有找到 enhancer 属性")
        
        return results
    
    
    def _load_to_module(self, 
                       module: nn.Module, 
                       state_dict: Dict, 
                       module_name: str) -> int:
        """
        加载状态字典到指定模块
        
        Args:
            module: 目标模块
            state_dict: 状态字典
            module_name: 模块名称（用于显示）
            
        Returns:
            成功加载的参数数量
        """
        # 获取当前模块的参数键
        current_keys = set(module.state_dict().keys())
        loaded_keys = set(state_dict.keys())
        
        # 计算匹配情况
        matched_keys = current_keys & loaded_keys
        missing_keys = current_keys - loaded_keys
        unexpected_keys = loaded_keys - current_keys
        
        if self.verbose:
            print(f"  🔍 {module_name}参数匹配:")
            print(f"    ✅ 匹配参数: {len(matched_keys)}")
            if missing_keys:
                print(f"    ⚠️  缺失参数: {len(missing_keys)}")
            if unexpected_keys:
                print(f"    ⚠️  意外参数: {len(unexpected_keys)}")
        
        # 创建新的状态字典（只包含匹配的参数）
        new_state_dict = module.state_dict()
        for key in matched_keys:
            new_state_dict[key] = state_dict[key]
        
        # 加载权重（非严格模式，允许部分参数不匹配）
        module.load_state_dict(new_state_dict, strict=False)
        
        return len(matched_keys)
    
class FasterRCNNWeightLoader:
    """
    FasterRCNN预训练权重加载器
    提供兼容性权重加载功能，支持部分权重加载
    适用于自定义FasterRCNN检测头的预训练初始化
    """
    
    def _load_pretrained_weights(self):
        """加载FasterRCNN预训练权重"""
        try:
            # 使用更新的torchvision API
            weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            pretrained_model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
            
            print("开始加载FastRCNN预训练权重...")
            
            # 调用修复后的权重加载方法
            self._load_compatible_weights(pretrained_model)
            print("🎉 FasterRCNN预训练权重加载成功！")
            
        except Exception as e:
            print(f"❌ 加载预训练权重失败: {e}")
            print("将使用随机初始化")
    
    def _load_compatible_weights(self, pretrained_model):
        """加载兼容的权重部分"""
        try:
            # RPN权重
            self.detector_head.rpn.head.load_state_dict(
                pretrained_model.rpn.head.state_dict()
            )
            print("✓ RPN权重加载完成")
            
            # ROI Heads权重
            self.detector_head.box_head.load_state_dict(
                pretrained_model.roi_heads.box_head.state_dict()
            )
            print("✓ ROI Box Head权重加载完成")
            
            # Box predictor权重 - 注意类别数不匹配，使用严格模式
            self.detector_head.box_predictor.load_state_dict(
                pretrained_model.roi_heads.box_predictor.state_dict(), 
                strict=False  # 允许类别数不匹配
            )
            print("✓ Box Predictor权重加载完成 (部分参数因类别数不匹配跳过)")
            
        except Exception as e:
            print(f"✗ 部分权重加载失败: {e}")