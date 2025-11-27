# test_model_output.py
"""简单测试脚本 - 检查模型检测输出是否为空"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
import os

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.models.Multitask_model import CollaborativeMultiTaskModel
from utils.config_loader import get_config

def test_model_detection_output():
    """测试模型检测输出"""
    print("🔍 开始测试模型检测输出...")
    
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载配置
    configs = get_config(use_experiment_config=True, create_exp_dir=False)
    model_config = configs['model']
    
    # 创建模型
    print("🔄 创建模型...")
    model = CollaborativeMultiTaskModel(cfg=model_config)
    model.to(device)
    model.eval()  # 设置为评估模式
    
    print("✅ 模型创建完成")
    print(f"模型结构: {model.__class__.__name__}")
    print(f"检测头类型: {model.detector_head.__class__.__name__}")
    
    # 创建模拟输入数据
    batch_size = 2
    height, width = 224, 224  # 假设的输入尺寸
    print(f"\n🎯 创建模拟输入: batch_size={batch_size}, size=({height}, {width})")
    
    # 随机生成输入图像
    dummy_input = torch.randn(batch_size, 3, height, width).to(device)
    print(f"输入张量形状: {dummy_input.shape}")
    
    # 模型推理
    print("\n🚀 开始模型推理...")
    with torch.no_grad():
        outputs = model(dummy_input, training_mode=False)
    
    print("✅ 模型推理完成")
    
    # 检查输出结构
    print(f"\n📊 输出键值: {list(outputs.keys())}")
    
    # 检查检测输出
    if 'detections' in outputs:
        detections = outputs['detections']
        print(f"检测输出类型: {type(detections)}")
        print(f"检测输出长度: {len(detections)}")
        
        # 分析每个检测结果
        total_detections = 0
        for i, det in enumerate(detections):
            print(f"\n📦 第 {i} 个检测结果:")
            print(f"  - boxes形状: {det['boxes'].shape if det['boxes'].numel() > 0 else '空张量'}")
            print(f"  - labels形状: {det['labels'].shape if det['labels'].numel() > 0 else '空张量'}")
            print(f"  - scores形状: {det['scores'].shape if det['scores'].numel() > 0 else '空张量'}")
            
            # 具体数值
            if det['boxes'].numel() > 0:
                print(f"  - boxes数量: {len(det['boxes'])}")
                print(f"  - 前两个boxes: {det['boxes'][:2]}")
                print(f"  - 前两个scores: {det['scores'][:2]}")
                print(f"  - 前两个labels: {det['labels'][:2]}")
                total_detections += len(det['boxes'])
            else:
                print(f"  - ❌ 没有检测到任何目标")
        
        print(f"\n📈 总检测数量: {total_detections}")
        
        # 检查置信度分布（如果有检测结果）
        if total_detections > 0:
            all_scores = torch.cat([det['scores'] for det in detections if det['scores'].numel() > 0])
            print(f"置信度统计:")
            print(f"  - 最小值: {all_scores.min().item():.4f}")
            print(f"  - 最大值: {all_scores.max().item():.4f}")
            print(f"  - 平均值: {all_scores.mean().item():.4f}")
            
            # 检查不同置信度阈值的检测数量
            thresholds = [0.01, 0.05, 0.1, 0.3, 0.5, 0.7]
            print(f"\n🎚️ 不同置信度阈值的检测数量:")
            for thresh in thresholds:
                count = sum([(det['scores'] > thresh).sum().item() for det in detections])
                print(f"  - 阈值 {thresh}: {count} 个检测")
    
    else:
        print("❌ 输出中没有 'detections' 键")
        print(f"可用键: {list(outputs.keys())}")
    
    # 检查增强输出
    if 'enhanced_img' in outputs:
        enhanced_img = outputs['enhanced_img']
        print(f"\n🖼️ 增强图像输出形状: {enhanced_img.shape}")
    else:
        print(f"\n❌ 输出中没有 'enhanced_img' 键")
    
    # 检查模型参数
    print(f"\n🔧 模型参数统计:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  - 总参数: {total_params:,}")
    print(f"  - 可训练参数: {trainable_params:,}")
    
    # 检查检测头特定参数
    print(f"\n🎯 检测头信息:")
    detector_head = model.detector_head
    print(f"  - 检测头类型: {detector_head.__class__.__name__}")
    
    # 检查FasterRCNN的配置参数
    if hasattr(detector_head, 'roi_heads'):
        roi_heads = detector_head.roi_heads
        print(f"  - ROI Heads分数阈值: {roi_heads.score_thresh}")
        print(f"  - 每图像检测数量: {roi_heads.detections_per_img}")
    
    if hasattr(detector_head, 'rpn'):
        rpn = detector_head.rpn
        print(f"  - RPN NMS阈值: {rpn.nms_thresh}")
    
    return total_detections > 0  # 返回是否有检测结果

def test_with_different_input_sizes():
    """测试不同输入尺寸"""
    print("\n" + "="*50)
    print("🔄 测试不同输入尺寸...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    configs = get_config(use_experiment_config=True, create_exp_dir=False)
    model_config = configs['model']
    
    model = CollaborativeMultiTaskModel(cfg=model_config)
    model.to(device)
    model.eval()
    
    # 测试不同尺寸
    test_sizes = [(224, 224), (320, 320), (416, 416), (512, 512)]
    
    for size in test_sizes:
        print(f"\n📐 测试输入尺寸: {size}")
        dummy_input = torch.randn(1, 3, size[0], size[1]).to(device)
        
        with torch.no_grad():
            outputs = model(dummy_input, training_mode=False)
        
        if 'detections' in outputs:
            detections = outputs['detections']
            total_detections = sum([len(det['boxes']) for det in detections])
            print(f"  检测数量: {total_detections}")

if __name__ == '__main__':
    print("🧪 模型检测输出测试脚本")
    print("="*50)
    
    # 主要测试
    has_detections = test_model_detection_output()
    
    if not has_detections:
        print(f"\n⚠️ 警告: 模型没有产生任何检测输出!")
        print("可能原因:")
        print("  1. 模型权重未正确加载")
        print("  2. 置信度阈值设置过高")
        print("  3. 输入数据与训练数据分布不匹配")
        print("  4. 检测头配置问题")
    else:
        print(f"\n✅ 测试通过: 模型产生了检测输出")
    
    # 可选：测试不同输入尺寸
    # test_with_different_input_sizes()
    
    print("\n🎉 测试完成")